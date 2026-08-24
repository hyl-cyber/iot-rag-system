print("=====✅ RAG完整业务代码已加载 =====")

from typing import List
import requests
from langchain_core.embeddings import Embeddings

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from pydantic import BaseModel, Field
from langchain_chroma import Chroma
from openai import OpenAI
import os
from fastapi.responses import JSONResponse

# =====================【计时装饰器】=====================
import time
from functools import wraps

def calc_time(func):
    @wraps(func)
    def wrapper(*args, **kwargs):
        start = time.time()
        result = func(*args, **kwargs)
        end = time.time()
        print(f"函数 {func.__name__} 执行耗时：{end-start:.4f}秒")
        return result
    return wrapper
# =========================================================

app = FastAPI(title="物联网知识库RAG系统", version="1.0")

# 1 参数校验异常处理器（顺序不能调换）
@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    return JSONResponse(
        status_code=422,
        content={
            "code": 422,
            "msg": "请求参数校验失败",
            "detail": exc.errors()
        }
    )

# 2 通用兜底异常
@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    return JSONResponse(
        status_code=500,
        content={"code": 500, "msg": f"服务器异常：{str(exc)}"}
    )

# ========== 全局配置【重中之重处理API_KEY】 ==========
API_KEY = "输入你的API的key"
BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
DB_PATH = "./iot_rag_db"
COLLECTION_NAME = "iot_rag_db"


# ========== 自定义通义向量Embedding ==========
class DashScopeEmbedding(Embeddings):
    def __init__(self, api_key: str, model_name: str = "text-embedding-v3"):
        self.api_key = api_key.strip()  # strip自动去除首尾空格换行！防御复制多出来的换行空格
        self.model = model_name
        self.url = "https://dashscope.aliyuncs.com/api/v1/services/embeddings/text-embedding/text-embedding"

    def embed_query(self, text: str) -> List[float]:
        resp = requests.post(
            self.url,
            headers={"Authorization": f"Bearer {self.api_key}"},
            json={
                "model": self.model,
                "input": {"texts": [text]}
            }
        )
        res_json = resp.json()
        if res_json.get("output") is None:
            raise Exception(f"向量接口异常：{res_json}")
        return res_json["output"]["embeddings"][0]["embedding"]

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        emb_result = []
        for text in texts:
            resp = requests.post(
                self.url,
                headers={"Authorization": f"Bearer {self.api_key}"},
                json={
                    "model": self.model,
                    "input": {"texts": [text]}
                }
            )
            res_json = resp.json()
            if res_json.get("output") is None:
                raise Exception(f"向量接口异常：{res_json}")
            emb_result.append(res_json["output"]["embeddings"][0]["embedding"])
        return emb_result


# ========== 请求响应模型 ==========
class QARequest(BaseModel):
    question: str = Field(..., max_length=2000, description="用户提问，最长2000字符")
    top_k: int = Field(default=3, gt=0, description="检索分片数量，必须大于0")

class QAResponse(BaseModel):
    code: int
    question: str
    answer: str
    sources: list[str]


# ========== 内部工具函数 ==========
def get_vector_db():
    embeddings = DashScopeEmbedding(api_key=API_KEY, model_name="text-embedding-v3")
    if not os.path.exists(DB_PATH):
        raise HTTPException(status_code=500, detail="知识库未初始化，请先构建向量库")
    return Chroma(
        embedding_function=embeddings,
        persist_directory=DB_PATH,
        collection_name=COLLECTION_NAME
    )

@calc_time
def rag_answer(question, top_k):
    db = get_vector_db()
    docs = db.similarity_search(question, k=top_k)
    print("====检索到的文档数量：", len(docs))
    for d in docs:
        print(d.page_content)

    context = ""
    sources = []
    for i, doc in enumerate(docs):
        context += f"【资料{i + 1}】{doc.page_content}\n\n"
        sources.append(f"片段{i + 1}")

    prompt = """你是专业物联网知识库助手，仅根据参考资料回答问题。
规则：
1. 严格基于资料内容，禁止编造任何信息
2. 无相关内容直接回复：抱歉，知识库中暂无相关内容
3. 回答简洁清晰，分点说明

参考资料：
{context}

用户问题：{question}
回答："""
    prompt = prompt.format(context=context, question=question)
    llm_client = OpenAI(api_key=API_KEY.strip(), base_url=BASE_URL)
    resp = llm_client.chat.completions.create(
        model="qwen-turbo",
        temperature=0.2,
        messages=[{"role": "user", "content": prompt}]
    )
    answer_text = resp.choices[0].message.content
    return answer_text, sources


# ========== 业务接口路由 ==========
@app.post("/api/qa", response_model=QAResponse, summary="知识库问答核心接口")
def qa_interface(req: QARequest):
    try:
        answer, sources = rag_answer(req.question, req.top_k)
        return {
            "code": 200,
            "question": req.question,
            "answer": answer,
            "sources": sources
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"问答服务执行失败：{str(e)}")

@app.get("/api/health", summary="服务健康检查接口")
def health_check():
    return {"status": "ok", "message": "RAG问答服务运行正常"}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("rag_api:app", host="127.0.0.1", port=8000, reload=True)