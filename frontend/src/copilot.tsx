import { useEffect, useRef, useState, type FormEvent } from "react";
import { useLocation, useSearchParams } from "react-router-dom";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import { MessageCircle, Plus, Send, Trash2, BookOpen } from "lucide-react";
import { api, post, number, defaults, type Inventory } from "./api";
import { Header, Status, Field, ForecastPicker } from "./components";
import { InventoryFields } from "./planning";

type Conversation = { id: string; title: string; created_at: string };
type Citation = {
  id: string;
  title: string;
  section: string;
  excerpt: string;
  scope: string;
  chunk_id?: string;
  record?: string;
};
type Block = { kind: string; title: string; data: unknown };
type Answer = {
  operation: string;
  answer: string;
  citations: Citation[];
  blocks: Block[];
  clarification: boolean;
  provider: string;
  provider_details?: { model?: string | null; requested_model?: string; latency_ms?: number; cost?: number | null } | null;
  retrieval: string;
  limitations: string[];
};
type Turn = {
  id: string;
  question: string;
  response: Answer;
  elapsed_ms: number;
  created_at: string;
};
type Capability = {
  enabled: boolean;
  provider_available: boolean;
  model: string | null;
  knowledge: { chunks: number; documents: number } | null;
  pgvector: boolean;
};

const suggestions = [
  "How does hidden demand reconstruction work?",
  "Which products have the highest estimated shortage risk?",
  "Compare Ridge and LSTM forecasts for store 0 product 4.",
  "Why is DL-B the provisional inventory policy?",
  "What happens if incoming inventory increases?",
  "Which factors influenced this forecast?",
];

function StructuredValue({
  value,
  depth = 0,
}: {
  value: unknown;
  depth?: number;
}) {
  if (value === null || value === undefined) return <span>Unavailable</span>;
  if (typeof value === "number") return <span>{number(value, 5)}</span>;
  if (typeof value === "string" || typeof value === "boolean")
    return <span>{String(value)}</span>;
  if (depth >= 4)
    return (
      <span>Additional detail available in the analytical workspace.</span>
    );
  if (Array.isArray(value))
    return (
      <div className="copilot-values">
        {value.slice(0, 12).map((item, i) => (
          <div key={i} className="copilot-value-card">
            <StructuredValue value={item} depth={depth + 1} />
          </div>
        ))}
      </div>
    );
  if (typeof value === "object") {
    const record = value as Record<string, unknown>;
    const scalar = Object.entries(record).filter(
      ([, v]) => typeof v !== "object" || v === null,
    );
    const nested = Object.entries(record).filter(
      ([, v]) => typeof v === "object" && v !== null,
    );
    return (
      <>
        <dl className="detail-list">
          {scalar.map(([key, v]) => (
            <div key={key}>
              <dt>{key.replaceAll("_", " ")}</dt>
              <dd>
                <StructuredValue value={v} depth={depth + 1} />
              </dd>
            </div>
          ))}
        </dl>
        {nested.map(([key, v]) => (
          <details key={key}>
            <summary>{key.replaceAll("_", " ")}</summary>
            <StructuredValue value={v} depth={depth + 1} />
          </details>
        ))}
      </>
    );
  }
  return null;
}

function BlockSummary({ block }: { block: Block }) {
  const rows = Array.isArray(block.data) ? block.data : [block.data];
  const records = rows.filter(
    (v): v is Record<string, unknown> => !!v && typeof v === "object",
  );
  if (
    !["forecast", "compare", "inventory", "policy", "risk"].includes(block.kind)
  )
    return (
      <details>
        <summary>View verified details</summary>
        <StructuredValue value={block.data} />
      </details>
    );
  return (
    <>
      {records.map((record, i) => {
        const inventory = record.inventory as
          Record<string, unknown> | undefined;
        const uncertainty = record.uncertainty as
          Record<string, unknown> | undefined;
        const prediction = record.prediction ?? record.point_forecast;
        return (
          <div className="copilot-result" key={i}>
            <div>
              <small>
                {record.model === "A"
                  ? "Ridge A"
                  : record.model === "DL-B"
                    ? "LSTM DL-B"
                    : String(record.model || "Forecast")}
              </small>
              <strong>{number(prediction, 5)}</strong>
              <span>Forecast · normalized units</span>
            </div>
            {inventory ? (
              <div>
                <small>Suggested order</small>
                <strong>{number(inventory.final_order, 5)}</strong>
                <span>{String(inventory.status || "")}</span>
              </div>
            ) : (
              <div>
                <small>90% interval</small>
                <strong>
                  {number(uncertainty?.lower_90)} –{" "}
                  {number(uncertainty?.upper_90)}
                </strong>
                <span>Calibrated interval</span>
              </div>
            )}
          </div>
        );
      })}
      <details>
        <summary>Full verified values</summary>
        <StructuredValue value={block.data} />
      </details>
    </>
  );
}

export function Reply({ answer }: { answer: Answer }) {
  return (
    <section className="copilot-reply">
      <div className="reply-meta">
        <span className="brand-mark">
          <MessageCircle size={18} />
        </span>
        <strong>FreshMind Copilot</strong>
        <span className="muted">
          {answer.provider === "live"
            ? `Provider-generated explanation${answer.provider_details?.model ? ` · ${answer.provider_details.model}` : ""}`
            : answer.provider === "local"
              ? "Verified local tool"
              : "Evidence excerpts · external generation unavailable"}
        </span>
      </div>
      <p className="reply-text">{answer.answer}</p>
      {answer.blocks.map((block, i) => (
        <div className="copilot-block" key={i}>
          <h3>{block.title}</h3>
          <BlockSummary block={block} />
        </div>
      ))}
      {answer.citations.length > 0 && (
        <div className="citation-group">
          <h3>
            <BookOpen size={16} /> Sources
          </h3>
          {answer.citations.map((c) => (
            <details key={c.id}>
              <summary>
                <strong>
                  [{c.id}] {c.title}
                </strong>{" "}
                · {c.section}
              </summary>
              <p>{c.excerpt}</p>
              <small>
                {c.scope}
                {c.record ? ` · Record ${c.record}` : ""}
              </small>
            </details>
          ))}
        </div>
      )}
      <small>{answer.limitations.join(" ")}</small>
    </section>
  );
}

export default function CopilotPage() {
  const [url, setUrl] = useSearchParams(),
    location = useLocation(),
    cache = useQueryClient();
  const [active, setActive] = useState(""),
    [question, setQuestion] = useState(""),
    [busy, setBusy] = useState(false),
    [error, setError] = useState(""),
    [deleting, setDeleting] = useState<Conversation | null>(null),
    [inventory, setInventory] = useState<Inventory>(
      (location.state as { inventory?: Inventory } | null)?.inventory ||
        defaults,
    ),
    [useInventory, setUseInventory] = useState(
      !!(location.state as { inventory?: Inventory } | null)?.inventory,
    ),
    [pending, setPending] = useState(""),
    [contextOpen, setContextOpen] = useState(!!url.get("forecast"));
  const forecast = url.get("forecast") || "";
  const chat = useRef<HTMLDivElement>(null);
  const retry = useRef<{ signature: string; id: string } | null>(null);
  const list = useQuery({
    queryKey: ["copilot-conversations"],
    queryFn: ({ signal }) =>
      api<Conversation[]>("/copilot/conversations", { signal }),
  });
  const status = useQuery({
    queryKey: ["copilot-status"],
    queryFn: ({ signal }) => api<Capability>("/copilot/status", { signal }),
    retry: false,
  });
  const messages = useQuery({
    queryKey: ["copilot-turns", active],
    enabled: !!active,
    queryFn: ({ signal }) =>
      api<Conversation & { turns: Turn[] }>(
        `/copilot/conversations/${active}`,
        { signal },
      ),
  });
  useEffect(() => {
    if (chat.current) chat.current.scrollTop = chat.current.scrollHeight;
  }, [messages.data, pending]);
  async function create() {
    setBusy(true);
    setError("");
    try {
      const c = await post<Conversation>("/copilot/conversations", {
        title: "Retail planning",
      });
      setActive(c.id);
      await cache.invalidateQueries({ queryKey: ["copilot-conversations"] });
    } catch (e) {
      setError(String(e));
    } finally {
      setBusy(false);
    }
  }
  async function submit(e: FormEvent) {
    e.preventDefault();
    if (!active || !question.trim()) return;
    setBusy(true);
    setError("");
    setPending(question);
    setContextOpen(false);
    const context = {
      ...(forecast ? { forecast_id: forecast } : {}),
      ...(useInventory ? { inventory } : {}),
    };
    const signature = JSON.stringify({
      conversation: active,
      question: question.trim(),
      context,
    });
    const requestId =
      retry.current?.signature === signature
        ? retry.current.id
        : crypto.randomUUID();
    retry.current = { signature, id: requestId };
    try {
      await post<Turn>(
        `/copilot/conversations/${active}/questions`,
        {
          request_id: requestId,
          question: question.trim(),
          context,
        },
        75000,
      );
      setQuestion("");
      retry.current = null;
      await cache.invalidateQueries({ queryKey: ["copilot-turns", active] });
    } catch (e) {
      setError(e instanceof Error ? e.message : "Question failed");
    } finally {
      setBusy(false);
      setPending("");
    }
  }
  async function remove() {
    if (!deleting) return;
    setBusy(true);
    try {
      await api(`/copilot/conversations/${deleting.id}`, { method: "DELETE" });
      if (active === deleting.id) setActive("");
      setDeleting(null);
      await cache.invalidateQueries({ queryKey: ["copilot-conversations"] });
    } catch (e) {
      setError(String(e));
    } finally {
      setBusy(false);
    }
  }
  return (
    <>
      <Header
        title="FreshMind Copilot"
        description="Ask about verified historical evidence, forecast records and replenishment decisions."
      />
      <div className="copilot-layout">
        <aside className="panel conversation-list">
          <button
            className="button full"
            disabled={busy}
            onClick={() => void create()}
          >
            <Plus size={18} /> New conversation
          </button>
          <h3>Conversations</h3>
          <Status
            loading={list.isLoading}
            error={list.error}
            empty={list.data?.length === 0}
          >
            {list.data?.map((c) => (
              <div
                className={`conversation-row ${active === c.id ? "selected" : ""}`}
                key={c.id}
              >
                <button onClick={() => setActive(c.id)} disabled={busy}>
                  <MessageCircle size={16} />
                  <span>
                    {c.title}
                    <small>{new Date(c.created_at).toLocaleDateString()}</small>
                  </span>
                </button>
                <button
                  aria-label={`Delete ${c.title}`}
                  className="icon-button"
                  disabled={busy}
                  onClick={() => setDeleting(c)}
                >
                  <Trash2 size={16} />
                </button>
              </div>
            ))}
          </Status>
        </aside>
        <section className="panel copilot-chat">
          <div className="copilot-status">
            <MessageCircle size={22} />
            <div>
              <strong>Evidence-grounded planning assistant</strong>
              <small>
                {status.data?.provider_available
                  ? `Configured generation: ${status.data.model}`
                  : "Local structured responses and retrieved evidence available"}
              </small>
            </div>
          </div>
          <Status loading={status.isLoading} error={status.error}>
            {status.data && !status.data.provider_available && (
              <p className="notice" role="status">
                External generation is unavailable. Copilot can return verified
                analytical results and knowledge excerpts.
              </p>
            )}
          </Status>
          <details
            className="copilot-context"
            open={contextOpen}
            onToggle={(e) => setContextOpen(e.currentTarget.open)}
          >
            <summary>Forecast and inventory context</summary>
            <ForecastPicker
              selected={forecast}
              onSelect={(id) => setUrl(id ? { forecast: id } : {})}
            />
            <label className="check">
              <input
                type="checkbox"
                checked={useInventory}
                onChange={(e) => setUseInventory(e.target.checked)}
              />{" "}
              Include inventory assumptions
            </label>
            {useInventory && (
              <InventoryFields value={inventory} onChange={setInventory} />
            )}
          </details>
          <div
            className="chat-messages"
            ref={chat}
            role="log"
            aria-label="Conversation messages"
          >
            <Status
              loading={messages.isLoading && !!active}
              error={messages.error}
            >
              {messages.data?.turns.map((t) => (
                <div key={t.id}>
                  <div className="user-bubble">{t.question}</div>
                  <Reply answer={t.response} />
                </div>
              ))}
            </Status>
            {!messages.data?.turns.length && !pending && (
              <div className="chat-welcome">
                <MessageCircle size={38} />
                <h2>What would you like to explore?</h2>
                <p>
                  Ask a question about the historical publication or select a
                  forecast to compare replenishment decisions.
                </p>
                <div className="suggestions">
                  {suggestions.map((q) => (
                    <button
                      key={q}
                      className="secondary"
                      onClick={() => setQuestion(q)}
                    >
                      {q}
                    </button>
                  ))}
                </div>
              </div>
            )}
            {pending && (
              <>
                <div className="user-bubble">{pending}</div>
                <div className="skeleton" role="status">
                  Retrieving verified evidence…
                </div>
              </>
            )}
          </div>
          {error && (
            <div className="error" role="alert">
              {error}
            </div>
          )}
          <form className="chat-composer" onSubmit={submit}>
            <Field label="Ask a question">
              <textarea
                maxLength={2000}
                rows={3}
                required
                value={question}
                onChange={(e) => setQuestion(e.target.value)}
                placeholder="Ask about forecasts, hidden demand or inventory…"
                onKeyDown={(e) => {
                  if (e.key === "Enter" && !e.shiftKey && active && !busy) {
                    e.preventDefault();
                    e.currentTarget.form?.requestSubmit();
                  }
                }}
              />
            </Field>
            <button
              className="button"
              disabled={!active || !question.trim() || busy}
            >
              <Send size={17} /> Send
            </button>
          </form>
          <small>
            Historical research · Read-only analytical tools · Normalized demand
            units
          </small>
        </section>
      </div>
      {deleting && (
        <dialog
          ref={(n) => {
            if (n && !n.open) n.showModal();
          }}
          className="dialog"
          aria-label="Delete conversation"
          onCancel={() => setDeleting(null)}
        >
          <h2>Delete conversation?</h2>
          <p>Its messages will be removed from your account.</p>
          <div className="row">
            <button className="secondary" onClick={() => setDeleting(null)}>
              Cancel
            </button>
            <button
              className="button"
              disabled={busy}
              onClick={() => void remove()}
            >
              Delete conversation
            </button>
          </div>
        </dialog>
      )}
    </>
  );
}
