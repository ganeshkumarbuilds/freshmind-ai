"""Allowlisted, versioned knowledge publication and bounded hybrid retrieval."""

import hashlib
import re
from dataclasses import dataclass
from threading import Lock
from time import perf_counter

import numpy as np
from sqlalchemy import select, text, update

from .artifacts import heavy_preflight
from .models import KnowledgeChunk, KnowledgeDocument, KnowledgePublication

CORPUS = (
    "README.md",
    "docs/problem-statement.md",
    "docs/data-dictionary.md",
    "docs/ml-architecture.md",
    "docs/evaluation-strategy.md",
    "docs/demand-reconstruction.md",
    "docs/deep-learning-forecasting.md",
    "docs/inventory-optimization.md",
    "docs/explainable-ai.md",
    "docs/user-guide.md",
    "reports/phase-8-final-report.md",
    "reports/phase-9-final-report.md",
    "reports/phase-10-final-report.md",
    "reports/phase-11-final-report.md",
    "reports/phase-12-final-report.md",
    "reports/phase-13-final-report.md",
    "reports/phase-14-final-report.md",
)
SCOPE = "Historical development through May 29; calibration through June 5; unlabeled June 6 forecasts."
DIMENSION = 384


def digest(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class Chunk:
    heading: str
    position: int
    content: str

    @property
    def fingerprint(self):
        return digest(self.heading + "\n" + self.content)


def chunk_markdown(markdown, max_words=380):
    """Keep hierarchical headings, paragraphs and table rows; repeat table header on split."""
    chunks = []
    headings = []
    buffer = []

    def flush():
        content = "\n".join(buffer).strip()
        if content:
            chunks.append(
                Chunk(
                    " / ".join(h[1] for h in headings) or "Overview",
                    len(chunks),
                    content,
                )
            )
        buffer.clear()

    table_header = []
    in_table = False
    for line in markdown.splitlines():
        match = re.match(r"^(#{1,6})\s+(.+)$", line)
        if match:
            flush()
            level = len(match[1])
            headings[:] = [h for h in headings if h[0] < level]
            headings.append((level, match[2]))
            in_table = False
            continue
        table = line.startswith("|")
        if table and not in_table:
            flush()
            table_header = [line]
        elif table and len(table_header) == 1 and re.match(r"^\|[\s:|-]+$", line):
            table_header.append(line)
        if not table and in_table:
            flush()
        if buffer and len(" ".join(buffer).split()) + len(line.split()) > max_words:
            flush()
            if table:
                buffer.extend(table_header)
        # Very long single lines are rare in the approved prose; bound each piece.
        words = line.split()
        if len(words) > max_words:
            flush()
            for start in range(0, len(words), max_words):
                buffer.append(" ".join(words[start : start + max_words]))
                flush()
        else:
            buffer.append(line)
        in_table = table
    flush()
    return chunks


def documents(root, paths=CORPUS):
    for source in paths:
        if source not in CORPUS:
            raise ValueError("Document is outside the approved corpus")
        path = (root / source).resolve()
        if not path.is_relative_to(root.resolve()):
            raise ValueError("Document escapes project root")
        content = path.read_text(encoding="utf-8")
        title = next(
            (line[2:] for line in content.splitlines() if line.startswith("# ")),
            path.stem,
        )
        yield source, title, digest(content), chunk_markdown(content)


class Embedder:
    def __init__(self, settings, allow_download=False):
        self.settings = settings
        self.allow_download = allow_download
        self.model = None
        self.lock = Lock()

    @property
    def version(self):
        return (
            f"{self.settings.embedding_model}@{self.settings.embedding_model_revision}"
        )

    def encode(self, texts):
        with self.lock:
            if self.model is None:
                heavy_preflight()
                from sentence_transformers import SentenceTransformer

                self.model = SentenceTransformer(
                    self.settings.embedding_model,
                    revision=self.settings.embedding_model_revision,
                    device="cpu",
                    local_files_only=not self.allow_download,
                    trust_remote_code=False,
                    cache_folder=str(
                        self.settings.artifact_root
                        / "data/processed/backend-local/hf-cache/hub"
                    ),
                )
                self.model.max_seq_length = 256
            vectors = self.model.encode(
                texts, batch_size=16, normalize_embeddings=True, show_progress_bar=False
            )
        result = np.asarray(vectors, dtype=np.float32)
        if result.shape != (len(texts), DIMENSION) or not np.isfinite(result).all():
            raise ValueError("Incompatible embedding dimensions or values")
        return result


def publish_knowledge(session, root, embedder=None):
    approved = list(documents(root))
    version = embedder.version if embedder else "keyword-only"
    identity = digest(
        version
        + "\n"
        + "\n".join(f"{source}:{fingerprint}" for source, _, fingerprint, _ in approved)
    )
    session.execute(text("SELECT pg_advisory_xact_lock(1500606)"))
    previous = session.get(KnowledgePublication, identity)
    session.execute(
        update(KnowledgePublication)
        .where(KnowledgePublication.active.is_(True))
        .values(active=False)
    )
    if previous:
        previous.active = True
        return {**previous.metadata_json, "publication": identity, "reused": True}
    started = perf_counter()
    cached = {}
    if embedder:
        cached = dict(
            session.execute(
                select(KnowledgeChunk.fingerprint, KnowledgeChunk.embedding)
                .join(KnowledgeDocument)
                .join(KnowledgePublication)
                .where(
                    KnowledgePublication.embedding_version == version,
                    KnowledgeChunk.embedding.is_not(None),
                )
            ).all()
        )
    publication = KnowledgePublication(
        id=identity, active=False, embedding_version=version, metadata_json={}
    )
    session.add(publication)
    session.flush()
    count = computed = 0
    for source, title, fingerprint, chunks in approved:
        document_id = digest(identity + source)
        session.add(
            KnowledgeDocument(
                id=document_id,
                publication_id=identity,
                source=source,
                title=title[:200],
                fingerprint=fingerprint,
                scope=SCOPE,
            )
        )
        session.flush()
        for start in range(0, len(chunks), 16):
            batch = chunks[start : start + 16]
            missing = [c for c in batch if c.fingerprint not in cached]
            if embedder and missing:
                vectors = embedder.encode(
                    [c.heading + "\n" + c.content for c in missing]
                )
                cached.update(
                    (c.fingerprint, vector.tolist())
                    for c, vector in zip(missing, vectors, strict=True)
                )
                computed += len(missing)
            for c in batch:
                session.add(
                    KnowledgeChunk(
                        id=digest(document_id + str(c.position)),
                        document_id=document_id,
                        heading=c.heading,
                        position=c.position,
                        content=c.content,
                        fingerprint=c.fingerprint,
                        embedding=cached.get(c.fingerprint),
                    )
                )
                count += 1
    publication.metadata_json = dict(
        documents=len(approved),
        chunks=count,
        computed_embeddings=computed,
        seconds=perf_counter() - started,
        embedding_version=version,
    )
    publication.active = True
    session.flush()
    return {**publication.metadata_json, "publication": identity, "reused": False}


def reciprocal_rank(*rankings):
    scores = {}
    for ranking in rankings:
        for rank, key in enumerate(ranking, 1):
            scores[key] = scores.get(key, 0) + 1 / (60 + rank)
    return sorted(scores, key=lambda key: (-scores[key], key))


def vector_available(session):
    return bool(
        session.scalar(
            text("SELECT EXISTS (SELECT 1 FROM pg_extension WHERE extname='vector')")
        )
    )


def retrieve(session, question, top_k, embedder=None, keyword_only=False):
    publication = session.scalar(
        select(KnowledgePublication).where(KnowledgePublication.active.is_(True))
    )
    if not publication:
        return [], "unindexed"
    terms = re.findall(r"[a-zA-Z0-9]+", question.lower())[:30]
    keyword = []
    if terms:
        query = " | ".join(terms)
        keyword = list(
            session.execute(
                text("""SELECT c.id, ts_rank(to_tsvector('english', d.title || ' ' || c.heading || ' ' || c.content), to_tsquery('english', :query)) AS score
            FROM knowledge_chunks c JOIN knowledge_documents d ON d.id=c.document_id WHERE d.publication_id=:publication
            AND to_tsvector('english', d.title || ' ' || c.heading || ' ' || c.content) @@ to_tsquery('english', :query)
            ORDER BY score DESC,c.id LIMIT :limit"""),
                {"query": query, "publication": publication.id, "limit": top_k * 4},
            ).all()
        )
    dense = []
    mode = "keyword"
    if (
        not keyword_only
        and embedder
        and publication.embedding_version == embedder.version
    ):
        try:
            vector = embedder.encode([question])[0]
        except (ImportError, OSError, RuntimeError, ValueError):
            vector = None
        if vector is not None:
            if vector_available(session):
                dense = list(
                    session.execute(
                        text(
                            """SELECT c.id, 1-(c.embedding::vector(384) <=> CAST(:vector AS vector(384))) AS score FROM knowledge_chunks c JOIN knowledge_documents d ON d.id=c.document_id WHERE d.publication_id=:publication AND c.embedding IS NOT NULL ORDER BY score DESC,c.id LIMIT :limit"""
                        ),
                        {
                            "vector": str(vector.tolist()),
                            "publication": publication.id,
                            "limit": top_k * 4,
                        },
                    ).all()
                )
                mode = "hybrid-pgvector"
            else:
                rows = session.execute(
                    select(KnowledgeChunk.id, KnowledgeChunk.embedding)
                    .join(KnowledgeDocument)
                    .where(
                        KnowledgeDocument.publication_id == publication.id,
                        KnowledgeChunk.embedding.is_not(None),
                    )
                ).all()
                dense = sorted(
                    ((key, float(np.dot(vector, values))) for key, values in rows),
                    key=lambda r: (-r[1], r[0]),
                )[: top_k * 4]
                mode = "hybrid-local-exact"
            dense = [(key, score) for key, score in dense if score >= 0.18]
    ranking = reciprocal_rank([r[0] for r in keyword], [r[0] for r in dense])[:top_k]
    if not ranking:
        return [], mode
    records = session.execute(
        select(KnowledgeChunk, KnowledgeDocument)
        .join(KnowledgeDocument)
        .where(KnowledgeChunk.id.in_(ranking))
    ).all()
    mapping = {c.id: (c, d) for c, d in records}
    evidence = []
    keyword_scores, dense_scores = dict(keyword), dict(dense)
    for index, key in enumerate(ranking, 1):
        c, d = mapping[key]
        evidence.append(
            dict(
                id=f"K{index}",
                chunk_id=key,
                title=d.title,
                section=c.heading,
                source=d.source,
                excerpt=c.content,
                scope=d.scope,
                publication=publication.id,
                keyword_score=keyword_scores.get(key),
                similarity=dense_scores.get(key),
                rank=index,
            )
        )
    return evidence, mode
