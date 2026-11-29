"""Temporal RAG with ChromaDB. Key feature: era filtering."""
import json
import hashlib
import os
import uuid
from pathlib import Path
from core.llm import LocalLLM

class TemporalRetriever:
    """
    Retrieves character profiles, era context, and story arcs.
    CRITICAL: Temporal gating — never retrieves from a future era.
    """
    
    def __init__(self, data_dir: str = "data", llm: LocalLLM | None = None, backend: str | None = None):
        self.data_dir = Path(data_dir)
        self.llm = llm or LocalLLM()
        self.backend = (backend or os.getenv("VECTOR_BACKEND", "chroma")).lower()
        self.db_dir = Path("./chroma_db")
        self.manifest_path = self.db_dir / "index_manifest.json"
        self.collection_name = os.getenv("QDRANT_COLLECTION", "multiverse")
        self.collection = None
        self.qdrant = None
        if self.backend == "chroma":
            self.collection = self._init_chroma()
        elif self.backend == "qdrant":
            self._init_qdrant()
        else:
            raise ValueError(f"Unsupported VECTOR_BACKEND: {self.backend}")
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

    def _qdrant_index_is_current(self, fingerprint: str) -> bool:
        if not self.qdrant.collection_exists(self.collection_name):
            return False
        if not self.qdrant.count(collection_name=self.collection_name, exact=True).count:
            return False
        points, _ = self.qdrant.scroll(
            collection_name=self.collection_name,
            limit=1,
            with_payload=["index_fingerprint"],
            with_vectors=False,
        )
        payload = points[0].payload or {} if points else {}
        return payload.get("index_fingerprint") == fingerprint

    def _ensure_qdrant_payload_indexes(self):
        """Create the indexes required for Qdrant's temporal metadata filters."""
        from qdrant_client import models

        schema = self.qdrant.get_collection(self.collection_name).payload_schema or {}
        fields = {
            "type": models.PayloadSchemaType.KEYWORD,
            "era_start": models.PayloadSchemaType.INTEGER,
            "era_end": models.PayloadSchemaType.INTEGER,
        }
        for field_name, field_schema in fields.items():
            if field_name not in schema:
                self.qdrant.create_payload_index(
                    collection_name=self.collection_name,
                    field_name=field_name,
                    field_schema=field_schema,
                    wait=True,
                )
    
    def _source_fingerprint(self) -> str:
        digest = hashlib.sha256()
        digest.update(b"multiverse-index-v3")
        digest.update(type(self.llm).__name__.encode("utf-8"))
        digest.update(getattr(self.llm, "embedding_model", "nomic-embed-text").encode("utf-8"))
        digest.update(str(getattr(self.llm, "embedding_dimensions", "default")).encode("utf-8"))
        for path in sorted(self.data_dir.rglob("*.json")):
            digest.update(path.relative_to(self.data_dir).as_posix().encode("utf-8"))
            digest.update(path.read_bytes())
        return digest.hexdigest()

    def _load_all_data(self, force: bool = False):
        """Load JSON records, reindexing only when source or embedding config changes."""
        fingerprint = self._source_fingerprint()
        if self.backend == "qdrant" and not force:
            if self._qdrant_index_is_current(fingerprint):
                self._ensure_qdrant_payload_indexes()
                return
        elif self.backend == "chroma" and not force and self.manifest_path.exists() and self.collection.count():
            try:
                manifest = json.loads(self.manifest_path.read_text())
            except (OSError, json.JSONDecodeError):
                manifest = {}
            if manifest.get("fingerprint") == fingerprint:
                return

        # Clear and reindex only on first build, changed sources, or explicit rebuild.
        # ChromaDB requires explicit IDs or a filter for delete().
        if self.backend == "chroma":
            existing_ids = self.collection.get(include=[])["ids"]
            if existing_ids:
                self.collection.delete(ids=existing_ids)
        
        docs = []
        metadatas = []
        ids = []
        
        # Load characters
        for f in self.data_dir.glob("characters/*.json"):
            data = json.loads(f.read_text())
            text = self._character_to_text(data)
            docs.append(text)
            metadatas.append({
                "type": "character",
                "entity": data["entity"],
                "era": data["era"],
                "era_start": self._era_start(data["era"]),
                "era_end": self._era_end(data["era"]),
            })
            ids.append(f"char_{f.stem}")
        
        # Load eras
        for f in self.data_dir.glob("eras/*.json"):
            data = json.loads(f.read_text())
            text = self._era_to_text(data)
            docs.append(text)
            metadatas.append({
                "type": "era",
                "entity": data["era"],
                "era": data["era"],
                "era_start": self._era_start(data["era"]),
                "era_end": self._era_end(data["era"]),
            })
            ids.append(f"era_{f.stem}")
        
        # Load arcs
        for f in self.data_dir.glob("arcs/*.json"):
            data = json.loads(f.read_text())
            text = self._arc_to_text(data)
            docs.append(text)
            metadatas.append({
                "type": "arc",
                "entity": data["arc"],
                "era": data["era"],
                "era_start": self._era_start(data["era"]),
                "era_end": self._era_end(data["era"]),
            })
            ids.append(f"arc_{f.stem}")
        
        # Load links
        links = json.loads((self.data_dir / "links.json").read_text())
        for i, link in enumerate(links["links"]):
            text = (
                f"Link: {link['comic_event']} ↔ {link['social_event']}. "
                f"Connection: {link['connection']}. "
                f"Characters: {', '.join(link['characters'])}."
            )
            docs.append(text)
            metadatas.append({
                "type": "link",
                "entity": link["comic_event"],
                "era": "",
                "era_start": 0,
                "era_end": 9999,
            })
            ids.append(f"link_{i}")
        
        # Embed and persist the corpus. The remote fingerprint avoids re-embedding
        # unchanged content after Streamlit restarts on an ephemeral filesystem.
        if docs:
            try:
                embeddings = self.llm.embed_many(docs, task_type="RETRIEVAL_DOCUMENT")
            except TypeError:
                embeddings = self.llm.embed_many(docs)
            if self.backend == "chroma":
                self.collection.add(
                    documents=docs, embeddings=embeddings,
                    metadatas=metadatas, ids=ids,
                )
                self.manifest_path.parent.mkdir(parents=True, exist_ok=True)
                self.manifest_path.write_text(json.dumps({
                    "fingerprint": fingerprint,
                    "document_count": len(docs),
                }, indent=2) + "\n")
            else:
                from qdrant_client import models

                if self.qdrant.collection_exists(self.collection_name):
                    self.qdrant.delete_collection(self.collection_name)
                self.qdrant.create_collection(
                    collection_name=self.collection_name,
                    vectors_config=models.VectorParams(
                        size=len(embeddings[0]), distance=models.Distance.COSINE
                    ),
                )
                self._ensure_qdrant_payload_indexes()
                points = [
                    models.PointStruct(
                        id=str(uuid.uuid5(uuid.NAMESPACE_URL, doc_id)),
                        vector=embedding,
                        payload={
                            **metadata,
                            "text": document,
                            "index_fingerprint": fingerprint,
                        },
                    )
                    for doc_id, document, metadata, embedding in zip(
                        ids, docs, metadatas, embeddings
                    )
                ]
                self.qdrant.upload_points(
                    collection_name=self.collection_name,
                    points=points,
                    batch_size=64,
                )
    
    def retrieve(self, query: str, era: str, top_k: int = 5) -> list[dict]:
        """
        Retrieve relevant context, FILTERED to the target era.
        This is the temporal gating mechanism.
        """
        return self.retrieve_batch([query], era, top_k=top_k)[0]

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
        # Map character name to filename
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
        }
        base = char_map.get(character, character.lower().replace(" ", "_"))
        era_key = era[:2] + "s"  # "1963-1969" → "1960s"
        return self.data_dir / "characters" / f"{base}_{era_key}.json"
    
    def _era_start(self, era: str) -> int:
        return int(era[:4])
    
    def _era_end(self, era: str) -> int:
        if "-" in era:
            return int(era.split("-")[1])
        return int(era[:4]) + 9
