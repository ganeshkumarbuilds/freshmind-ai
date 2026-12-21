import { useState, type FormEvent } from "react";
import { useQuery } from "@tanstack/react-query";
import { Link, Navigate, useNavigate } from "react-router-dom";
import {
  ArrowRight,
  ChartNoAxesCombined,
  ShoppingBasket,
  ScanSearch,
  Layers3,
  ShieldCheck,
  SlidersHorizontal,
  Eye,
  EyeOff,
} from "lucide-react";
import { api, number, post, type Statistics } from "./api";
import { useAuth } from "./auth";
import { Brand, Field, Status } from "./components";
const features = [
  {
    icon: ScanSearch,
    title: "Uncover hidden demand",
    text: "Estimate demand concealed by historical stockouts.",
  },
  {
    icon: ChartNoAxesCombined,
    title: "Forecast with confidence",
    text: "Compare verified models and calibrated uncertainty.",
  },
  {
    icon: ShieldCheck,
    title: "Understand uncertainty",
    text: "Review prediction intervals and calibration support.",
  },
  {
    icon: ShoppingBasket,
    title: "Optimize replenishment",
    text: "Balance estimated shortages and surplus using your assumptions.",
  },
  {
    icon: Layers3,
    title: "Explain every forecast",
    text: "Inspect model attribution and inventory decision breakdowns.",
  },
  {
    icon: SlidersHorizontal,
    title: "Plan better scenarios",
    text: "Compare, save and revisit inventory decisions.",
  },
];
export function Home() {
  const q = useQuery({
    queryKey: ["public"],
    queryFn: ({ signal }) => api<Statistics>("/public/statistics", { signal }),
  });
  return (
    <div className="landing">
      <nav className="public-nav">
        <Brand />
        <div className="nav-links">
          <a href="#features">Features</a>
          <a href="#methodology">Methodology</a>
        </div>
        <div className="row">
          <Link className="plain" to="/login">
            Log in
          </Link>
          <Link className="button" to="/register">
            Get started <ArrowRight size={16} />
          </Link>
        </div>
      </nav>
      <main>
        <section className="hero">
          <div className="hero-copy">
            <span className="eyebrow">
              RETAIL INTELLIGENCE · HISTORICAL RESEARCH
            </span>
            <h1>
              Forecast smarter.
              <br />
              Stock <em>fresher.</em>
            </h1>
            <p>
              Make informed replenishment decisions with hidden demand
              reconstruction, calibrated forecasts and explainable inventory
              planning.
            </p>
            <div className="row wrap">
              <Link className="button" to="/register">
                Get started <ArrowRight size={18} />
              </Link>
              <a className="secondary" href="#features">
                Explore features
              </a>
            </div>
            <div className="hero-foot">
              <ShieldCheck size={18} /> Built on verified historical retail data
            </div>
          </div>
          <div className="hero-image">
            <img
              src="/produce.webp"
              alt="Fresh vegetables arranged in produce crates"
            />
            <div className="image-note">
              <span className="green-dot" /> Decision support for fresh retail
            </div>
          </div>
        </section>
        <section className="stats-band">
          <Status loading={q.isLoading} error={q.error}>
            {q.data && (
              <div className="stats-grid">
                {[
                  [q.data.series_count, "Store-product series"],
                  [q.data.stores, "Stores"],
                  [q.data.products, "Products"],
                  [q.data.explanations.summary_rows, "Published forecasts"],
                ].map(([v, l]) => (
                  <div key={String(l)}>
                    <strong>{number(v, 0)}</strong>
                    <span>{l}</span>
                  </div>
                ))}
              </div>
            )}
          </Status>
          <small>Verified historical publication · June 6, 2024</small>
        </section>
        <section className="section" id="features">
          <div className="section-title">
            <span className="eyebrow">FROM DATA TO DECISION</span>
            <h2>Everything you need to plan with confidence.</h2>
            <p>
              One workflow from observed sales to a transparent replenishment
              recommendation.
            </p>
          </div>
          <div className="feature-grid">
            {features.map(({ icon: Icon, title, text }) => (
              <article className="feature" key={title}>
                <Icon size={26} />
                <h3>{title}</h3>
                <p>{text}</p>
              </article>
            ))}
          </div>
        </section>
        <section className="method section" id="methodology">
          <div>
            <span className="eyebrow">SCIENTIFIC FOUNDATION</span>
            <h2>Sales tell only part of the story.</h2>
            <p>
              When products sell out, customer demand can disappear from
              recorded sales. FreshMind estimates hidden demand, then evaluates
              forecasts and inventory decisions on chronological historical
              data.
            </p>
            <ol>
              <li>Select a store and product.</li>
              <li>Compare the published forecasts and uncertainty.</li>
              <li>
                Enter inventory assumptions and calculate a suggested order.
              </li>
            </ol>
          </div>
          <div className="evidence">
            <h3>Measured research evidence</h3>
            <Status loading={q.isLoading} error={q.error}>
              {q.data?.development_metrics.map((m) => (
                <div
                  className="evidence-row"
                  key={`${m.experiment}-${m.cohort}`}
                >
                  <span>
                    {m.experiment} ·{" "}
                    {m.cohort === "all" ? "observed sales" : "unflagged proxy"}
                  </span>
                  <strong>{number(m.wape, 2)}% WAPE</strong>
                </div>
              ))}
            </Status>
            <p>
              Development metrics and simulated inventory costs are research
              estimates. June 6 outcomes are reserved.
            </p>
          </div>
        </section>
      </main>
      <footer>
        <Brand />
        <span>FreshMind AI · Research-based retail planning</span>
        <a href="#methodology">Methodology</a>
      </footer>
    </div>
  );
}
export function AuthPage({ register = false }: { register?: boolean }) {
  const auth = useAuth(),
    navigate = useNavigate();
  const [email, setEmail] = useState(""),
    [password, setPassword] = useState(""),
    [show, setShow] = useState(false),
    [error, setError] = useState(""),
    [busy, setBusy] = useState(false);
  if (auth.user) return <Navigate to="/app" replace />;
  async function submit(e: FormEvent) {
    e.preventDefault();
    setError("");
    setBusy(true);
    try {
      if (register) await post("/auth/register", { email, password });
      await auth.login(email, password);
      navigate("/app", { replace: true });
    } catch (e) {
      setError(e instanceof Error ? e.message : "Unable to authenticate");
    } finally {
      setBusy(false);
    }
  }
  return (
    <div className="auth-page">
      <div className="auth-side">
        <Brand />
        <div className="auth-message">
          <h2>
            Better decisions.
            <br />
            Fresher shelves.
          </h2>
          <p>
            Explore verified forecasts and transparent inventory
            recommendations.
          </p>
        </div>
        <img src="/produce.webp" alt="Fresh supermarket produce" />
      </div>
      <main className="auth-main">
        <Link to="/" className="muted">
          ← Back to homepage
        </Link>
        <form className="auth-form" onSubmit={submit}>
          <h1>{register ? "Create your account" : "Welcome back"}</h1>
          <p>
            {register
              ? "Start exploring the retail planning workspace."
              : "Sign in to your FreshMind workspace."}
          </p>
          <Field label="Email address">
            <input
              type="email"
              autoComplete="email"
              required
              value={email}
              onChange={(e) => setEmail(e.target.value)}
              placeholder="you@example.com"
            />
          </Field>
          <Field label="Password">
            <div className="password">
              <input
                type={show ? "text" : "password"}
                required
                minLength={register ? 12 : 1}
                maxLength={128}
                autoComplete={register ? "new-password" : "current-password"}
                value={password}
                onChange={(e) => setPassword(e.target.value)}
              />
              <button
                type="button"
                aria-label={show ? "Hide password" : "Show password"}
                onClick={() => setShow(!show)}
              >
                {show ? <EyeOff size={18} /> : <Eye size={18} />}
              </button>
            </div>
          </Field>
          {register && <small>At least 12 characters.</small>}
          {error && (
            <div className="error" role="alert">
              {error}
            </div>
          )}
          <button className="button full" disabled={busy}>
            {busy ? "Please wait…" : register ? "Create account" : "Sign in"}{" "}
            <ArrowRight size={17} />
          </button>
          <p>
            {register ? "Already registered?" : "New to FreshMind?"}{" "}
            <Link to={register ? "/login" : "/register"}>
              {register ? "Sign in" : "Create account"}
            </Link>
          </p>
        </form>
      </main>
    </div>
  );
}
