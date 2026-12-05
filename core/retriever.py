"""Temporal RAG with ChromaDB or Qdrant. Key feature: era filtering."""
from __future__ import annotations

import json
import hashlib
import logging
import os
import time
import uuid
from pathlib import Path

from core.llm import LocalLLM

LOGGER = logging.getLogger(__name__)

# Bump this when stored payloads or embedding semantics change. A mismatch
# forces a full rebuild instead of reusing vectors from an older index.
INDEX_FORMAT_VERSION = "multiverse-index-v5"


class TemporalRetriever:
    """
    Retrieves character profiles, era context, and story arcs.
    CRITICAL: Temporal gating — never retrieves from a future era.
    """
    
    def __init__(self, data_dir: str = "data", llm: LocalLLM | None = None, backend: str | None = None, auto_load: bool = True):
        self.data_dir = Path(data_dir)
        self.llm = llm or LocalLLM()
        self.backend = (backend or os.getenv("VECTOR_BACKEND", "chroma")).lower()
        self.db_dir = Path("./chroma_db")
        self.manifest_path = self.db_dir / "index_manifest.json"
        self.collection_name = os.getenv("QDRANT_COLLECTION", "multiverse")
        self.collection = None
        self.qdrant = None
        self.index_version = ""
        if self.backend == "chroma":
            self.collection = self._init_chroma()
        elif self.backend == "qdrant":
            self._init_qdrant()
        else:
            raise ValueError(f"Unsupported VECTOR_BACKEND: {self.backend}")
        if auto_load:
            self._load_all_data()
    
    def _init_chroma(self):
        """Initialize local ChromaDB collection."""
        import chromadb

        client = chromadb.PersistentClient(path=str(self.db_dir))
        return client.get_or_create_collection(
            name="multiverse",
            metadata={"hnsw:space": "cosine"}
        )

    def _init_qdrant(self):
        from qdrant_client import QdrantClient

        url = os.getenv("QDRANT_URL")
        api_key = os.getenv("QDRANT_API_KEY")
        if not url or not api_key:
            raise ValueError("QDRANT_URL and QDRANT_API_KEY are required for Qdrant")
        self.qdrant = QdrantClient(url=url, api_key=api_key)

    def _embedding_fingerprint(self) -> str:
        """Identify the embedding configuration stored with each point."""
        digest = hashlib.sha256()
        digest.update(INDEX_FORMAT_VERSION.encode("utf-8"))
        digest.update(type(self.llm).__name__.encode("utf-8"))
        digest.update(
            getattr(self.llm, "embedding_model", "nomic-embed-text").encode("utf-8")
        )
        digest.update(
            str(getattr(self.llm, "embedding_dimensions", "default")).encode("utf-8")
        )
        return digest.hexdigest()

    def _doc_hash(self, text: str, metadata: dict) -> str:
        """Hash the content and metadata that make up one indexed record."""
        digest = hashlib.sha256()
        digest.update(text.encode("utf-8"))
        digest.update(
            json.dumps(metadata, sort_keys=True, ensure_ascii=False).encode("utf-8")
        )
        return digest.hexdigest()

    def _ensure_qdrant_payload_indexes(self, collection_name: str | None = None):
        """Create the indexes required for Qdrant's temporal metadata filters."""
        from qdrant_client import models

        name = collection_name or self.collection_name
        schema = self.qdrant.get_collection(name).payload_schema or {}
        fields = {
            "type": models.PayloadSchemaType.KEYWORD,
            "era_start": models.PayloadSchemaType.INTEGER,
            "era_end": models.PayloadSchemaType.INTEGER,
            "universe": models.PayloadSchemaType.KEYWORD,
            "continuity": models.PayloadSchemaType.KEYWORD,
            "gender": models.PayloadSchemaType.KEYWORD,
            "role": models.PayloadSchemaType.KEYWORD,
            "team": models.PayloadSchemaType.KEYWORD,
        }
        for field_name, field_schema in fields.items():
            if field_name not in schema:
                self.qdrant.create_payload_index(
                    collection_name=name,
                    field_name=field_name,
                    field_schema=field_schema,
                    wait=True,
                )

    def _source_fingerprint(self) -> str:
        digest = hashlib.sha256()
        digest.update(self._embedding_fingerprint().encode("utf-8"))
        for path in sorted(self.data_dir.rglob("*.json")):
            digest.update(path.relative_to(self.data_dir).as_posix().encode("utf-8"))
            digest.update(path.read_bytes())
        return digest.hexdigest()

    def _build_documents(self) -> tuple[list[str], list[str], list[dict], list[str]]:
        """Return the record ids, texts, metadata, and content hashes for the corpus."""
        docs = []
        metadatas = []
        ids = []

        # Corpus records without explicit continuity metadata are labeled
        # comics/unspecified: their files describe comic eras and issues, but
        # do not establish a more precise continuity.
        def metadata_for(kind: str, data: dict, path: Path) -> dict:
            if kind == "character":
                source_title = "; ".join(data.get("key_issues", [])) or data["entity"]
                era = data["era"]
            elif kind == "era":
                source_title = "; ".join(data.get("comics_published", [])) or data["era"]
                era = data["era"]
            elif kind == "arc":
                source_title = data.get("arc", path.stem)
                era = data["era"]
            else:
                source_title = data.get("comic_event", path.stem)
                era = ""
            result = {
                "type": kind,
                "entity": data.get("entity") or data.get("arc") or source_title,
                "universe": str(data.get("universe", "comics")).lower(),
                "continuity": str(data.get("continuity", "unspecified")).lower(),
                "source_title": source_title,
                "source_type": kind,
                "source_path": path.relative_to(self.data_dir).as_posix(),
                "era": era,
                "era_start": self._era_start(era) if era else 0,
                "era_end": self._era_end(era) if era else 9999,
                "gender": str(data.get("gender", "unspecified")).lower() if kind == "character" else "unspecified",
                "role": str(data.get("role", "character")).lower() if kind == "character" else kind,
                "team": str(data.get("team", "")),
                "tags": ", ".join(data.get("tags", [])),
                "supports": ", ".join(data.get("supports", [])),
            }
            return result

        # Load characters
        for f in self.data_dir.glob("characters/*.json"):
            data = json.loads(f.read_text())
            text = self._character_to_text(data)
            docs.append(text)
            metadatas.append(metadata_for("character", data, f))
            ids.append(f"char_{f.stem}")

        # Load eras
        for f in self.data_dir.glob("eras/*.json"):
            data = json.loads(f.read_text())
            text = self._era_to_text(data)
            docs.append(text)
            metadatas.append(metadata_for("era", data, f))
            ids.append(f"era_{f.stem}")

        # Load arcs
        for f in self.data_dir.glob("arcs/*.json"):
            data = json.loads(f.read_text())
            text = self._arc_to_text(data)
            docs.append(text)
            metadatas.append(metadata_for("arc", data, f))
            ids.append(f"arc_{f.stem}")

        # Load links
        links = json.loads((self.data_dir / "links.json").read_text())
        links_path = self.data_dir / "links.json"
        for i, link in enumerate(links["links"]):
            text = (
                f"Link: {link['comic_event']} ↔ {link['social_event']}. "
                f"Connection: {link['connection']}. "
                f"Characters: {', '.join(link['characters'])}."
            )
            docs.append(text)
            metadatas.append(metadata_for("link", link, links_path))
            ids.append(f"link_{i}")

        hashes = [
            self._doc_hash(document, metadata)
            for document, metadata in zip(docs, metadatas)
        ]
        return ids, docs, metadatas, hashes

    def _load_all_data(self, force: bool = False):
        """Load JSON records, reindexing only when source or embedding config changes."""
        fingerprint = self._source_fingerprint()
        self.index_version = fingerprint

        if self.backend == "qdrant":
            self._sync_qdrant(force=force)
            return

        if not force and self.manifest_path.exists() and self.collection.count():
            try:
                manifest = json.loads(self.manifest_path.read_text())
            except (OSError, json.JSONDecodeError):
                manifest = {}
            if manifest.get("fingerprint") == fingerprint:
                return

        ids, docs, metadatas, _ = self._build_documents()
        # ChromaDB requires explicit IDs or a filter for delete().
        existing_ids = self.collection.get(include=[])["ids"]
        if existing_ids:
            self.collection.delete(ids=existing_ids)

        if docs:
            embeddings = self._embed_documents(docs)
            self.collection.add(
                documents=docs, embeddings=embeddings,
                metadatas=metadatas, ids=ids,
            )
            self.manifest_path.parent.mkdir(parents=True, exist_ok=True)
            self.manifest_path.write_text(json.dumps({
                "fingerprint": fingerprint,
                "document_count": len(docs),
            }, indent=2) + "\n")

    def _embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed documents in batches, preserving the query/document task split."""
        if not texts:
            return []
        embeddings: list[list[float]] = []
        for start in range(0, len(texts), 100):
            batch = texts[start : start + 100]
            try:
                embeddings.extend(
                    self.llm.embed_many(batch, task_type="RETRIEVAL_DOCUMENT")
                )
            except TypeError:
                embeddings.extend(self.llm.embed_many(batch))
        return embeddings

    def _scroll_qdrant(self) -> dict[str, dict]:
        """Read existing point ids, content hashes, and vectors for reuse."""
        existing: dict[str, dict] = {}
        offset = None
        while True:
            points, offset = self.qdrant.scroll(
                collection_name=self.collection_name,
                limit=256,
                offset=offset,
                with_payload=["doc_hash", "embedding_fingerprint"],
                with_vectors=True,
            )
            for point in points:
                payload = point.payload or {}
                vector = point.vector
                if isinstance(vector, dict):
                    vector = next(iter(vector.values()), None)
                if vector is None:
                    continue
                existing[str(point.id)] = {
                    "vector": list(vector),
                    "doc_hash": payload.get("doc_hash"),
                    "embedding_fingerprint": payload.get("embedding_fingerprint"),
                }
            if offset is None:
                break
        return existing

    def _sync_qdrant(self, force: bool = False) -> None:
        """Build a staging collection, verify it, then swap it into place.

        Unchanged documents reuse their existing vectors, so only new or edited
        records are embedded. A changed embedding configuration (or ``force``)
        re-embeds everything. The live collection is never modified in place.
        """
        from qdrant_client import models

        ids, docs, metadatas, hashes = self._build_documents()
        if not ids:
            return

        embedding_fingerprint = self._embedding_fingerprint()
        index_fingerprint = self._source_fingerprint()
        expected_ids = {
            str(uuid.uuid5(uuid.NAMESPACE_URL, doc_id)) for doc_id in ids
        }

        # Recover from an interrupted swap: if the configured name is missing,
        # a previously verified staging collection can be promoted without
        # re-embedding anything.
        if not self.qdrant.collection_exists(self.collection_name):
            self._recover_qdrant_target(
                expected_ids, embedding_fingerprint, index_fingerprint
            )

        existing: dict[str, dict] = {}
        if self.qdrant.collection_exists(self.collection_name):
            existing = self._scroll_qdrant()

        # Reuse vectors only when every stored point came from the current
        # embedding configuration and this is not an explicit full rebuild.
        can_reuse = bool(existing) and not force and all(
            point["embedding_fingerprint"] == embedding_fingerprint
            for point in existing.values()
        )

        vectors: dict[str, list[float]] = {}
        to_embed: list[tuple[str, str]] = []

        for doc_id, text, metadata, doc_hash in zip(ids, docs, metadatas, hashes):
            point_id = str(uuid.uuid5(uuid.NAMESPACE_URL, doc_id))
            cached = existing.get(point_id)
            if can_reuse and cached and cached["doc_hash"] == doc_hash:
                vectors[point_id] = cached["vector"]
            else:
                to_embed.append((point_id, text))

        if (
            not to_embed
            and can_reuse
            and set(vectors) == expected_ids == set(existing)
        ):
            self._ensure_qdrant_payload_indexes()
            LOGGER.info("Qdrant index is current (%d documents)", len(vectors))
            return

        new_vectors = self._embed_documents([text for _, text in to_embed])
        for (point_id, _), vector in zip(to_embed, new_vectors):
            vectors[point_id] = vector

        points = []
        for doc_id, text, metadata, doc_hash in zip(ids, docs, metadatas, hashes):
            point_id = str(uuid.uuid5(uuid.NAMESPACE_URL, doc_id))
            points.append(
                models.PointStruct(
                    id=point_id,
                    vector=vectors[point_id],
                    payload={
                        **metadata,
                        "text": text,
                        "doc_hash": doc_hash,
                        "embedding_fingerprint": embedding_fingerprint,
                        "index_format": INDEX_FORMAT_VERSION,
                        "index_fingerprint": index_fingerprint,
                    },
                )
            )

        staging = f"{self.collection_name}__staging_{uuid.uuid4().hex[:12]}"
        LOGGER.info(
            "Building Qdrant staging collection %s (%d reused, %d embedded)",
            staging,
            len(points) - len(to_embed),
            len(to_embed),
        )
        try:
            self.qdrant.create_collection(
                collection_name=staging,
                vectors_config=models.VectorParams(
                    size=len(points[0].vector), distance=models.Distance.COSINE
                ),
            )
            self._ensure_qdrant_payload_indexes(staging)
            self.qdrant.upload_points(
                collection_name=staging,
                points=points,
                batch_size=64,
                wait=True,
            )
            uploaded = self.qdrant.count(
                collection_name=staging, exact=True
            ).count
            if uploaded != len(points):
                raise RuntimeError(
                    f"Staging collection {staging} has {uploaded} points, "
                    f"expected {len(points)}"
                )
            previous = self._activate_qdrant_collection(staging)
        except Exception:
            self._discard_staging_collection(staging)
            raise

        if previous and previous != staging:
            try:
                if self.qdrant.collection_exists(previous):
                    self.qdrant.delete_collection(previous)
                    LOGGER.info("Deleted previous Qdrant collection %s", previous)
            except Exception:
                LOGGER.warning(
                    "Could not delete previous Qdrant collection %s; it can be "
                    "removed manually",
                    previous,
                    exc_info=True,
                )

        LOGGER.info("Qdrant index ready (%d documents)", len(points))

    def _staging_collections(self) -> list[str]:
        prefix = f"{self.collection_name}__staging_"
        return sorted(
            collection.name
            for collection in self.qdrant.get_collections().collections
            if collection.name.startswith(prefix)
        )

    def _staging_collection_is_complete(
        self,
        staging: str,
        expected_ids: set[str],
        embedding_fingerprint: str,
        index_fingerprint: str,
    ) -> bool:
        """Check that a retained staging collection matches the current corpus."""
        try:
            count = self.qdrant.count(collection_name=staging, exact=True).count
            if count != len(expected_ids):
                return False

            seen: set[str] = set()
            embedding_fingerprints: set[str] = set()
            index_fingerprints: set[str] = set()
            offset = None
            while True:
                points, offset = self.qdrant.scroll(
                    collection_name=staging,
                    limit=256,
                    offset=offset,
                    with_payload=["embedding_fingerprint", "index_fingerprint"],
                    with_vectors=False,
                )
                for point in points:
                    payload = point.payload or {}
                    seen.add(str(point.id))
                    embedding_fingerprints.add(
                        payload.get("embedding_fingerprint")
                    )
                    index_fingerprints.add(payload.get("index_fingerprint"))
                if offset is None:
                    break

            return (
                seen == expected_ids
                and embedding_fingerprints == {embedding_fingerprint}
                and index_fingerprints == {index_fingerprint}
            )
        except Exception:
            LOGGER.warning(
                "Could not inspect staging collection %s", staging, exc_info=True
            )
            return False

    def _recover_qdrant_target(
        self,
        expected_ids: set[str],
        embedding_fingerprint: str,
        index_fingerprint: str,
    ) -> bool:
        """Promote a verified staging collection left by an interrupted swap."""
        for staging in self._staging_collections():
            if not self._staging_collection_is_complete(
                staging, expected_ids, embedding_fingerprint, index_fingerprint
            ):
                continue
            LOGGER.warning(
                "Recovering %s from verified staging collection %s",
                self.collection_name,
                staging,
            )
            try:
                self._create_alias_with_retry(staging)
                return True
            except Exception:
                LOGGER.error(
                    "Could not promote staging collection %s; it is retained",
                    staging,
                    exc_info=True,
                )
                return False
        return False

    def _create_alias_with_retry(self, staging: str) -> None:
        from qdrant_client import models

        last_error = None
        for attempt in range(3):
            try:
                self.qdrant.update_collection_aliases(
                    change_aliases_operations=[
                        models.CreateAliasOperation(
                            create_alias=models.CreateAlias(
                                collection_name=staging,
                                alias_name=self.collection_name,
                            )
                        )
                    ]
                )
                return
            except Exception as exc:
                last_error = exc
                if attempt < 2:
                    time.sleep(1 + attempt)
        if last_error:
            raise last_error

    def _switch_alias_with_retry(self, staging: str) -> None:
        from qdrant_client import models

        last_error = None
        for attempt in range(3):
            try:
                self.qdrant.update_collection_aliases(
                    change_aliases_operations=[
                        models.DeleteAliasOperation(
                            delete_alias=models.DeleteAlias(
                                alias_name=self.collection_name
                            )
                        ),
                        models.CreateAliasOperation(
                            create_alias=models.CreateAlias(
                                collection_name=staging,
                                alias_name=self.collection_name,
                            )
                        ),
                    ]
                )
                return
            except Exception as exc:
                last_error = exc
                if attempt < 2:
                    time.sleep(1 + attempt)
        if last_error:
            raise last_error

    def _activate_qdrant_collection(self, staging: str) -> str | None:
        """Point the configured name at staging and return the previous name."""
        aliases = {
            alias.alias_name: alias.collection_name
            for alias in self.qdrant.get_aliases().aliases
        }
        previous = aliases.get(self.collection_name)

        if previous:
            # One atomic request switches the alias from the old collection.
            self._switch_alias_with_retry(staging)
            return previous

        if self.qdrant.collection_exists(self.collection_name):
            # One-time migration from a concrete collection to an alias. The
            # staging collection already holds a complete copy, so a failure
            # here leaves the data intact for a retry.
            self.qdrant.delete_collection(self.collection_name)

        self._create_alias_with_retry(staging)
        return None

    def _discard_staging_collection(self, staging: str) -> None:
        """Remove a failed staging collection without risking the live data."""
        try:
            aliases = {
                alias.alias_name: alias.collection_name
                for alias in self.qdrant.get_aliases().aliases
            }
            if aliases.get(self.collection_name) == staging:
                return
            if not self.qdrant.collection_exists(self.collection_name):
                LOGGER.error(
                    "Keeping staging collection %s because %s is missing",
                    staging,
                    self.collection_name,
                )
                return
            if self.qdrant.collection_exists(staging):
                self.qdrant.delete_collection(staging)
        except Exception:
            LOGGER.warning(
                "Could not clean up staging collection %s", staging, exc_info=True
            )
    
    def retrieve(self, query: str, era: str, top_k: int = 5) -> list[dict]:
        """
        Retrieve relevant context, FILTERED to the target era.
        This is the temporal gating mechanism.
        """
        return self.retrieve_batch([query], era, top_k=top_k)[0]

    def search(
        self,
        query: str,
        top_k: int = 5,
        universe: str | None = None,
        continuity: str | None = None,
    ) -> list[dict]:
        """Search the full corpus, optionally filtering by universe/continuity."""
        try:
            query_embedding = self.llm.embed_many(
                [query], task_type="RETRIEVAL_QUERY"
            )[0]
        except TypeError:
            query_embedding = self.llm.embed_many([query])[0]

        filters = []
        if universe:
            filters.append({"universe": {"$eq": universe.lower()}})
        if continuity:
            filters.append({"continuity": {"$eq": continuity.strip().lower()}})

        if self.backend == "chroma":
            kwargs = {
                "query_embeddings": [query_embedding],
                "n_results": top_k,
            }
            if filters:
                kwargs["where"] = filters[0] if len(filters) == 1 else {"$and": filters}
            results = self.collection.query(**kwargs)
            documents = results.get("documents", [[]])[0]
            metadatas = results.get("metadatas", [[]])[0]
            distances = results.get("distances", [[]])[0]
            ids = results.get("ids", [[]])[0]
            return [
                {
                    "id": doc_id,
                    "text": document,
                    "metadata": metadata,
                    "distance": distance,
                }
                for doc_id, document, metadata, distance in zip(
                    ids, documents, metadatas, distances
                )
            ]

        from qdrant_client import models

        conditions = []
        if universe:
            conditions.append(models.FieldCondition(
                key="universe", match=models.MatchValue(value=universe.lower())
            ))
        if continuity:
            conditions.append(models.FieldCondition(
                key="continuity", match=models.MatchValue(value=continuity.strip().lower())
            ))
        query_filter = models.Filter(must=conditions) if conditions else None
        result = self.qdrant.query_points(
            collection_name=self.collection_name,
            query=query_embedding,
            query_filter=query_filter,
            limit=top_k,
            with_payload=True,
        )
        return [
            {
                "id": str(point.id),
                "text": (point.payload or {}).get("text", ""),
                "metadata": {
                    key: value for key, value in (point.payload or {}).items()
                    if key not in {"text", "index_fingerprint"}
                },
                "distance": 1.0 - point.score,
            }
            for point in result.points
        ]

    def retrieve_batch(self, queries: list[str], era: str, top_k: int = 5) -> list[list[dict]]:
        """Retrieve several queries for one era using a single embedding request."""
        if not queries:
            return []
        era_start = self._era_start(era)
        era_end = self._era_end(era)

        # Apply temporal gating before vector ranking so future-era matches
        # cannot crowd relevant documents out of the top_k results.
        try:
            query_embeddings = self.llm.embed_many(
                queries, task_type="RETRIEVAL_QUERY"
            )
        except TypeError:
            query_embeddings = self.llm.embed_many(queries)

        if self.backend == "chroma":
            results = self.collection.query(
                query_embeddings=query_embeddings,
                n_results=top_k,
                where={
                    "$or": [
                        {"type": "link"},
                        {
                            "$and": [
                                {"era_start": {"$lte": era_end}},
                                {"era_end": {"$gte": era_start}},
                            ]
                        },
                    ]
                },
            )
            ranked_results = [
                [
                    {"text": doc, "metadata": meta, "distance": dist}
                    for doc, meta, dist in zip(documents, metadatas, distances)
                ]
                for documents, metadatas, distances in zip(
                    results["documents"], results["metadatas"], results["distances"]
                )
            ]
        else:
            from qdrant_client import models

            temporal_filter = models.Filter(
                should=[
                    models.FieldCondition(
                        key="type", match=models.MatchValue(value="link")
                    ),
                    models.Filter(
                        must=[
                            models.FieldCondition(
                                key="era_start", range=models.Range(lte=era_end)
                            ),
                            models.FieldCondition(
                                key="era_end", range=models.Range(gte=era_start)
                            ),
                        ]
                    ),
                ]
            )
            ranked_results = []
            for query_embedding in query_embeddings:
                result = self.qdrant.query_points(
                    collection_name=self.collection_name,
                    query=query_embedding,
                    query_filter=temporal_filter,
                    limit=top_k,
                    with_payload=True,
                )
                ranked_results.append([
                    {
                        "text": point.payload.get("text", ""),
                        "metadata": {
                            key: value for key, value in point.payload.items()
                            if key not in {"text", "index_fingerprint"}
                        },
                        "distance": 1.0 - point.score,
                    }
                    for point in result.points
                ])
        
        # Keep a defensive check in case the database contains older or
        # malformed metadata from a previous index.
        query_results = []
        for candidates in ranked_results:
            filtered = []
            for candidate in candidates:
                doc = candidate["text"]
                meta = candidate["metadata"]
                doc_start = meta.get("era_start", 0)
                doc_end = meta.get("era_end", 9999)
                # Temporal gate: the doc's era must overlap with the target era.
                if doc_start <= era_end and doc_end >= era_start:
                    filtered.append(candidate)
            query_results.append(filtered[:top_k])

        return query_results
    
    def get_character_profile(self, character: str, era: str) -> dict:
        """Direct lookup of a character's era profile."""
        # Try exact match first
        era_file = self._character_filename(character, era)
        if era_file and era_file.exists():
            return json.loads(era_file.read_text())
        
        # Fallback: search in ChromaDB
        results = self.retrieve(f"{character} personality {era}", era, top_k=3)
        return results[0]["text"] if results else {}
    
    def _character_to_text(self, data: dict) -> str:
        p = data.get("personality", {})
        team_themes = next(
            (value for key, value in data.items() if key.startswith("team_themes_")),
            [],
        )
        return (
            f"{data['entity']} in the {data['era']}. "
            f"Role: {data.get('role', 'character')}. "
            f"Gender: {data.get('gender', 'unspecified')}. "
            f"Universe: {data.get('universe', 'comics')}. "
            f"Continuity: {data.get('continuity', 'unspecified')}. "
            f"Team: {data.get('team', 'N/A')}. "
            f"Supports: {', '.join(data.get('supports', []))}. "
            f"Tags: {', '.join(data.get('tags', []))}. "
            f"First appeared: {data.get('first_appearance', 'unknown')}. "
            f"Key issues: {', '.join(data.get('key_issues', []))}. "
            f"Personality: {', '.join(p.get('traits', []))}. "
            f"Speech patterns: {', '.join(p.get('speech_patterns', []))}. "
            f"Decision making: {', '.join(p.get('decision_making', []))}. "
            f"Team themes: {', '.join(team_themes)}. "
            f"Members: {', '.join(data.get('members', []))}. "
            f"Political lens: {data.get('political_lens', 'N/A')}. "
            f"Cannot do: {', '.join(data.get('what_he_cannot_do', data.get('what_they_cannot_do', [])))}."
        )
    
    def _era_to_text(self, data: dict) -> str:
        issues = "; ".join(
            f"{i['name']}: {', '.join(i['key_events'][:3])} (tone: {i['cultural_tone']})"
            for i in data["social_issues"]
        )
        comics = "; ".join(data.get("comics_published", []))
        return f"Era {data['era']}. Social issues: {issues}. Comics published: {comics}."
    
    def _arc_to_text(self, data: dict) -> str:
        themes = "; ".join(data.get("themes", []))
        parallels = "; ".join(
            f"{k}: {v}" for k, v in data.get("social_parallels", {}).items()
        )
        return f"Arc: {data['arc']} ({data['era']}, {data['issues']}). Themes: {themes}. Social parallels: {parallels}."
    
    def _character_filename(self, character: str, era: str) -> Path:
        # Map display names and aliases to the stable filename stems used in data/characters.
        char_map = {
            "Tony Stark": "stark",
            "Stark": "stark",
            "Iron Man": "stark",
            "Captain America": "cap",
            "Steve Rogers": "cap",
            "X-Men": "xmen",
            "Professor X": "xmen",
            "Hulk": "hulk",
            "Bruce Banner": "hulk",
            "Wasp": "wasp",
            "Janet van Dyne": "wasp",
            "Invisible Woman": "invisible_woman",
            "Sue Storm": "invisible_woman",
            "Susan Storm": "invisible_woman",
            "Jean Grey": "jean_grey",
            "Marvel Girl": "jean_grey",
            "Scarlet Witch": "scarlet_witch",
            "Wanda Maximoff": "scarlet_witch",
            "Black Widow": "black_widow",
            "Natasha Romanoff": "black_widow",
            "Storm": "storm",
            "Ororo Munroe": "storm",
            "Carol Danvers": "carol_danvers",
            "Captain Marvel": "carol_danvers",
            "Ms. Marvel": "ms_marvel",
            "Valkyrie": "valkyrie",
            "Brunnhilde": "valkyrie",
            "She-Hulk": "she_hulk",
            "Jennifer Walters": "she_hulk",
            "Kitty Pryde": "kitty_pryde",
            "Shadowcat": "kitty_pryde",
            "Rogue": "rogue",
            "Anna Marie": "rogue",
            "Monica Rambeau": "monica_rambeau",
            "Okoye": "okoye",
            "Shuri": "shuri",
            "Hope van Dyne": "hope_van_dyne",
            "Kamala Khan": "kamala_khan",
            "Pepper Potts": "pepper_potts",
            "Rescue": "pepper_potts",
            "Peggy Carter": "peggy_carter",
            "Agent Carter": "peggy_carter",
            "Jane Foster": "jane_foster",
            "Mary Jane Watson": "mary_jane_watson",
            "Mary Jane": "mary_jane_watson",
            "MJ": "mj",
            "Gwen Stacy": "gwen_stacy",
            "Spider-Gwen": "gwen_stacy",
            "Betty Ross": "betty_ross",
            "Elizabeth Ross": "betty_ross",
            "Darcy Lewis": "darcy_lewis",
            "Nakia": "nakia",
            "Happy Hogan": "happy_hogan",
            "Wong": "wong",
            "Thor": "thor",
            "Loki": "loki",
            "Spider-Man": "spider_man",
            "Peter Parker": "spider_man",
            "Wolverine": "wolverine",
            "Logan": "wolverine",
            "Black Panther": "black_panther",
            "T'Challa": "black_panther",
            "Doctor Strange": "doctor_strange",
            "Stephen Strange": "doctor_strange",
            "Magneto": "magneto",
            "Erik Lehnsherr": "magneto",
        }
        base = char_map.get(character, character.lower().replace(" ", "_"))
        try:
            start_year = int(era[:4])
        except (TypeError, ValueError):
            start_year = 1960

        # Resolve mantles and shared names by decade. The same alias can point to
        # different people across eras (Ms. Marvel, Wasp, Captain Marvel, MJ).
        if base == "ms_marvel":
            base = "kamala_khan" if start_year >= 2010 else "carol_danvers"
        elif base == "carol_danvers" and character == "Captain Marvel" and 1980 <= start_year < 1990:
            base = "monica_rambeau"
        elif base == "wasp" and start_year >= 2010:
            base = "hope_van_dyne"
        elif base == "mj" and start_year < 2010:
            base = "mary_jane_watson"
        elif base == "mary_jane_watson" and start_year >= 2010:
            base = "mj"

        # "1963-1969" and "1960s" both map to "1960s"; "2010s" maps to "2010s".
        era_key = f"{start_year // 10 * 10}s"
        return self.data_dir / "characters" / f"{base}_{era_key}.json"
    
    def _era_start(self, era: str) -> int:
        return int(era[:4])
    
    def _era_end(self, era: str) -> int:
        if "-" in era:
            return int(era.split("-")[1])
        return int(era[:4]) + 9
