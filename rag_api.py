from typing import List
import requests
from langchain_core.embeddings import Embeddings

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from openai import OpenAI
import os

# ========== 全局配置（需自行修改密钥） ==========
API_KEY = "填入你的api key"
BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
DB_PATH = "./iot_rag_db"
COLLECTION_NAME = "iot_rag_db"


# ========== 自定义通义向量Embedding ==========
class DashScopeEmbedding(Embeddings):
    def __init__(self, api_key: str, model_name: str = "text-embedding-v3"):
        self.api_key = api_key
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
        # 逐条调用接口，和构建脚本逻辑完全保持一致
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

# 新的向量实例
embeddings = DashScopeEmbedding(api_key=API_KEY, model_name="text-embedding-v3")


# ========== 初始化服务与AI模型 ==========
app = FastAPI(title="物联网知识库RAG系统", version="1.0")


# 初始化大模型客户端
llm_client = OpenAI(api_key=API_KEY, base_url=BASE_URL)


# ========== 自定义请求、响应数据模型（参数自动校验） ==========
# 问答请求模型
class QARequest(BaseModel):
    question: str
    top_k: int = 3


# 问答响应模型（统一返回格式）
class QAResponse(BaseModel):
    code: int
    question: str
    answer: str
    sources: list[str]


# ========== 内部工具函数 ==========
# 加载本地向量知识库
def get_vector_db():
    if not os.path.exists(DB_PATH):
        raise HTTPException(status_code=500, detail="知识库未初始化，请先构建向量库")
    return Chroma(
        embedding_function=embeddings,
        persist_directory=DB_PATH,
        collection_name=COLLECTION_NAME
    )


# RAG检索+大模型问答核心逻辑
def rag_answer(question, top_k):
    db = get_vector_db()
    # 相似度检索知识库片段
    docs = db.similarity_search(question, k=top_k)
    # =========新增打印调试========
    print("====检索到的文档数量：", len(docs))
    for d in docs:
        print(d.page_content)
    # =============================

    # 拼接参考上下文、记录来源片段
    context = ""
    sources = []
    for i, doc in enumerate(docs):
        context += f"【资料{i + 1}】{doc.page_content}\n\n"
        sources.append(f"片段{i + 1}")

    # 约束性Prompt（严格限定知识库回答，禁止编造）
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

    # 调用通义千问模型生成回答
    resp = llm_client.chat.completions.create(
        model="qwen-turbo",
        temperature=0.2,
        messages=[{"role": "user", "content": prompt}]
    )
    answer_text = resp.choices[0].message.content
    return answer_text, sources


# ========== 业务接口路由 ==========
# 核心问答接口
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


# 服务健康检查接口
@app.get("/api/health", summary="服务健康检查接口")
def health_check():
    return {"status": "ok", "message": "RAG问答服务运行正常"}


# 本地直接启动入口
if __name__ == "__main__":
    import uvicorn

    uvicorn.run("rag_api:app", host="127.0.0.1", port=8000, reload=True)