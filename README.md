Vector Database qdrant Search API (FastAPI + Qdrant)

    This project implements a semantic scholarship search engine using:

FastAPI – REST API

Qdrant – Vector Database

Sentence Transformers – Text embeddings

.env configuration – Secure secrets handling

It supports:

insert (JSON → embeddings)

Semantic search

Production-ready configuration

🚀 Features
🔍 Semantic Search (Natural language)
🧠 Vector embeddings (SentenceTransformer)
🗄️ Qdrant Vector DB
🔐 Secrets via .env
📦 Git-ready structure


Prerequisites
Python 3.10+
Qdrant Cloud account (or local Qdrant)
pip / pip3


▶️ Run the Application
uvicorn app:app --host 127.0.0.1 --port 8000


Swagger UI:

http://127.0.0.1:8000/docs

🧩 API Endpoints
1️⃣ Create Collection

Creates the Qdrant collection for scholarships.

Endpoint
POST /collection/create


Curl
curl --location --request POST 'http://127.0.0.1:8000/collection/create' \
--header 'accept: application/json'


Response
{
  "status": "success",
  "message": "Collection created"
}

2️⃣ Insert Scholarships (Vector Upsert)

Converts scholarship JSON → embeddings → stores in Qdrant.

Endpoint
POST /scholarships


Curl
curl --location 'http://127.0.0.1:8000/scholarships' \
--header 'Content-Type: application/json' \
--data '[
  {
    "scholarship_id": 1,
    "name": "SBI Asha Scholarship",
    "eligibility": "Students from EWS",
    "class_name": "Class 9 to 12",
    "income_limit": "Less than 3 lakh",
    "deadline": "2025-09-30",
    "amount": "Up to INR 15000",
    "provider": "SBI Foundation"
  }
]'


Response
{
  "status": "success",
  "inserted": 1
}

3️⃣ Semantic Search (Vector Search)

Search scholarships using natural language.

Endpoint
POST /scholarships/search


Curl
curl --location 'http://127.0.0.1:8000/scholarships/search' \
--header 'Content-Type: application/json' \
--data '{
  "query": "scholarship for class 10 students from low income families",
  "limit": 5
}'


Response
{
  "query": "scholarship for class 10 students from low income families",
  "count": 1,
  "results": [
    {
      "score": 0.73,
      "data": {
        "scholarship_id": 1,
        "name": "SBI Asha Scholarship",
        "class": "Class 9 to 12",
        "provider": "SBI Foundation",
        "amount": "Up to INR 15000"
      }
    }
  ]
}

🧠 How Semantic Search Works
User Query
   ↓
Sentence Transformer Embedding
   ↓
Vector Search (Qdrant)
   ↓
Most Relevant Scholarships


This is true AI search, not keyword matching.
