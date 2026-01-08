import os
import asyncio
from collections import Counter
from fastapi import FastAPI
from pydantic import BaseModel
from litellm import batch_completion, completion
from langchain_community.vectorstores import Chroma
from langchain_openai import OpenAIEmbeddings
from langchain_core.documents import Document

app = FastAPI()

# --- CONFIG ---
os.environ["OPENAI_API_KEY"] = "SK-ANDA"
os.environ["GEMINI_API_KEY"] = "KEY-ANDA"
DB_FOLDER = "./db"

embeddings = OpenAIEmbeddings()
vector_db = Chroma(persist_directory=DB_FOLDER, embedding_function=embeddings)

MODELS = [
    "gpt-4o",
    "gemini/gemini-1.5-flash",
    "groq/llama3-70b-8192",
    "mistral/mistral-large-latest"
]

class TextRequest(BaseModel):
    user_text: str

# --- LOGIC ---
def get_majority_vote(results):
    answers = [r['result'] for r in results]
    counts = Counter(answers)
    majority_answer, count = counts.most_common(1)[0]
    confidence = (count / len(results)) * 100
    return majority_answer, confidence

async def final_judge(user_text, all_corrections, context):
    judge_prompt = f"""Teks Asli: {user_text}\nReferensi: {context}\nHasil AI: {all_corrections}\n
    Pilih atau gabungkan hasil terbaik sesuai referensi. Berikan teks akhirnya saja."""
    
    res = await asyncio.to_thread(completion, model="gpt-4o", messages=[{"role": "user", "content": judge_prompt}])
    return res.choices[0].message.content

# --- ENDPOINT ---
@app.post("/process-correction")
async def process_correction(request: TextRequest):
    docs = vector_db.similarity_search(request.user_text, k=2)
    context = "\n".join([d.page_content for d in docs])

    sys_prompt = f"Perbaiki typo/tata bahasa sesuai referensi ini:\n{context}\n\nBerikan hasil akhir saja."
    messages = [[{"role": "system", "content": sys_prompt}, {"role": "user", "content": request.user_text}]] * len(MODELS)

    try:
        responses = batch_completion(model=MODELS, messages=messages, temperature=0.2)
        
        results = []
        for i, res in enumerate(responses):
            results.append({"model": MODELS[i], "result": res.choices[0].message.content})

        majority_ans, conf = get_majority_vote(results)
        best_ans = await final_judge(request.user_text, results, context)

        return {
            "best_answer": best_ans,
            "consensus": majority_ans,
            "confidence": f"{conf}%",
            "details": results
        }
    except Exception as e:
        return {"error": str(e)}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)