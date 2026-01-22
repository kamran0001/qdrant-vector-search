import uuid
from typing import List

from fastapi import FastAPI
from pydantic import BaseModel

from qdrant_client import QdrantClient
from qdrant_client.models import ( VectorParams, Distance, PointStruct, Filter, FieldCondition, MatchValue )
from sentence_transformers import SentenceTransformer
from qdrant_client.models import SearchRequest as QdrantSearchRequest

import os
from dotenv import load_dotenv


# =========================
# CONFIG
# =========================
load_dotenv()
QDRANT_URL = os.getenv("QDRANT_URL")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY")
COLLECTION_NAME = os.getenv("QDRANT_COLLECTION", "scholarships")
VECTOR_SIZE = int(os.getenv("QDRANT_VECTOR_SIZE", 384))


# =========================
# INIT
# =========================
app = FastAPI(title="Scholarship Vector CRUD API")

client = QdrantClient(
    url=QDRANT_URL,
    api_key=QDRANT_API_KEY
)

embedding_model = SentenceTransformer("all-MiniLM-L6-v2")


# =========================
# MODELS
# =========================
class Scholarship(BaseModel):
    scholarship_id: int
    name: str
    eligibility: str
    class_name: str
    income_limit: str
    deadline: str
    amount: str
    provider: str


class SearchRequest(BaseModel):
    query: str
    limit: int = 5


class UpdateAmountRequest(BaseModel):
    scholarship_id: int
    amount: str


# =========================
# HELPERS
# =========================
def scholarship_to_text(s: Scholarship) -> str:
    return (
        f"Scholarship Name: {s.name}. "
        f"Provided by {s.provider}. "
        f"Eligibility: {s.eligibility}. "
        f"Applicable class: {s.class_name}. "
        f"Income limit: {s.income_limit}. "
        f"Scholarship amount: {s.amount}. "
        f"Deadline: {s.deadline}."
    )


# =========================
# CREATE COLLECTION
# =========================
@app.post("/collection/create")
def create_collection():
    client.recreate_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(
            size=VECTOR_SIZE,
            distance=Distance.COSINE
        )
    )
    return {"status": "success", "message": "Collection created"}


# =========================
# INSERT (CREATE)
# =========================
@app.post("/scholarships")
def insert_scholarships(scholarships: List[Scholarship]):
    texts = [scholarship_to_text(s) for s in scholarships]
    vectors = embedding_model.encode(texts)
    vectors = vectors.tolist()

    points = []
    for s, vec in zip(scholarships, vectors):
        payload = s.dict()
        payload["class"] = payload.pop("class_name")  # normalize key

        points.append(
            PointStruct(
                id=str(uuid.uuid4()),
                vector=vec,
                payload=payload
            )
        )

    client.upsert(
        collection_name=COLLECTION_NAME,
        points=points
    )

    return {"status": "success", "inserted": len(points)}


# =========================
# READ – SEMANTIC SEARCH
# =========================
@app.post("/scholarships/search")
def search_scholarships(req: SearchRequest):
    # 1️⃣ Convert query to vector
    query_vector = embedding_model.encode(req.query)
    query_vector = query_vector.tolist()

    # 2️⃣ Search Qdrant
    results = client.query_points(
        collection_name=COLLECTION_NAME,
        query=query_vector,
        limit=req.limit
    )

    points = results.points

    # 3️⃣ Format response
    return {
        "query": req.query,
        "count": len(points),
        "results": [
            {
                "score": r.score,
                "scholarship": r.payload
            }
            for r in points
        ]
    }


# @app.post("/scholarships/search")
# def search_scholarships(req: SearchRequest):
#     # 1️⃣ Convert query to vector
#     query_vector = embedding_model.encode(req.query)
#     query_vector = query_vector.tolist()

#     # 2️⃣ Vector search (CORRECT for qdrant-client 1.16.2)
#     results = client.query_points(
#         collection_name=COLLECTION_NAME,
#         query=query_vector,
#         limit=req.limit
#     )

#     points = results.points

#     # 3️⃣ Format response
#     return {
#         "query": req.query,
#         "count": len(points),
#         "results": [
#             {
#                 "score": p.score,
#                 "scholarship": p.payload
#             }
#             for p in points
#         ]
#     }




# =========================
# READ – FILTER BY PROVIDER
# =========================
@app.get("/scholarships/provider/{provider}")
def filter_by_provider(provider: str):
    results = client.search(
        collection_name=COLLECTION_NAME,
        query_vector=[0.0] * VECTOR_SIZE,
        limit=20,
        query_filter=Filter(
            must=[
                FieldCondition(
                    key="provider",
                    match=MatchValue(value=provider)
                )
            ]
        )
    )

    return {"results": [r.payload for r in results]}


# =========================
# UPDATE
# =========================
@app.put("/scholarships/amount")
def update_scholarship_amount(req: UpdateAmountRequest):
    client.set_payload(
        collection_name=COLLECTION_NAME,
        payload={"amount": req.amount},
        filter=Filter(
            must=[
                FieldCondition(
                    key="scholarship_id",
                    match=MatchValue(value=req.scholarship_id)
                )
            ]
        )
    )

    return {"status": "success", "message": "Amount updated"}


# =========================
# DELETE
# =========================
@app.delete("/scholarships/{scholarship_id}")
def delete_scholarship(scholarship_id: int):
    client.delete(
        collection_name=COLLECTION_NAME,
        points_selector=Filter(
            must=[
                FieldCondition(
                    key="scholarship_id",
                    match=MatchValue(value=scholarship_id)
                )
            ]
        )
    )

    return {"status": "success", "message": "Scholarship deleted"}
