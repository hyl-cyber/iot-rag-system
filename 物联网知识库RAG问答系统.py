"""
物联网知识库RAG问答系统 V1.0
完整流程：文档加载 → 文本切块 → 向量化入库 → 语义检索 → 大模型生成 → 答案溯源
【版本：DashScope原生接口，不使用langchain_openai，规避400兼容bug】
"""
from typing import List
import requests
from langchain_core.embeddings import Embeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from openai import OpenAI

# ========== 全局配置 【必须和rag_api.py完全一模一样！！】 ==========
API_KEY = "填写你的api-key"
BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
DB_PATH = "./iot_rag_db"
COLLECTION_NAME = "iot_rag_db"
CHAT_MODEL = "qwen-turbo"


# ========== 和rag_api完全相同的自定义向量类 DashScopeEmbedding ==========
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
        # 循环逐条调用，彻底规避批量参数bug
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


# 向量实例（原生dashscope，不再用OpenAIEmbeddings）
embeddings = DashScopeEmbedding(api_key=API_KEY, model_name="text-embedding-v3")
# 大模型客户端，这个可以继续用兼容模式调用qwen‑turbo聊天
llm_client = OpenAI(api_key=API_KEY, base_url=BASE_URL)


# ========== 步骤1：构建测试知识库 ==========
def build_knowledge_base():
    knowledge_text = """
    DS18B20是一款数字温度传感器，采用单总线通信协议，测量范围为-55℃到+125℃。
    该传感器精度可达±0.5℃，供电电压3.0V-5.5V，常用于室温检测、工业温控场景。
    接线方式：VCC接3.3V/5V电源，GND接地，DQ引脚接单片机IO口，需要接上拉电阻。

    MQ-2烟雾传感器属于气敏传感器，可检测液化气、丙烷、氢气、烟雾等多种可燃气体。
    工作电压5V，输出分为模拟量输出和数字量输出两种，灵敏度可通过电位器调节。
    常用于家庭火灾报警、工业燃气泄漏检测场景，使用寿命约3年。

    ESP32是一款集成WiFi和蓝牙的物联网微控制器，采用Xtensa双核32位处理器，主频最高240MHz。
    支持Arduino、MicroPython、IDF多种开发方式，拥有GPIO、ADC、I2C、SPI、UART等丰富外设接口。
    可对接各类传感器，将数据上传云端，实现远程监控，适合各类物联网项目开发。

    DHT11是温湿度一体传感器，温度测量范围0-50℃，精度±2℃，湿度测量范围20%-90%RH，精度±5%RH。
    采用单总线协议，成本低，适合对精度要求不高的民用场景，比如智能家居温湿度检测。
    """

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=120,
        chunk_overlap=20,
        separators=["\n\n", "\n", "。", " ", ""]
    )
    docs = splitter.create_documents(
        texts=[knowledge_text],
        metadatas=[{"source": "物联网基础知识库.txt"}]
    )
    print(f"文本切块完成，共{len(docs)}个文本块")

    vector_db = Chroma.from_documents(
        documents=docs,
        embedding=embeddings,
        persist_directory=DB_PATH,
        collection_name=COLLECTION_NAME,
    )
    print("✅向量库构建完成，已持久化到本地")
    return vector_db


# ========== 步骤2：向量相似度检索 ==========
def search_relevant_docs(vector_db, query, top_k=3):
    results = vector_db.similarity_search(query, k=top_k)
    return results


# ========== 步骤3：RAG全链路问答 ==========
def rag_chat(vector_db, question):
    docs = vector_db.similarity_search(question, k=3)
    context = "\n".join([doc.page_content for doc in docs])
    sources = list(set([doc.metadata.get("source", "未知文档") for doc in docs]))

    prompt_template = """
    你是专业的物联网技术知识库助手，必须严格基于下方提供的参考资料回答用户问题。

    回答规则：
    1.优先使用下方参考资料作答；
    2.若参考资料无相关内容，可结合自身专业知识库回答，需注明【该内容未收录本地知识库，为大模型通用知识】；
    3.回答简洁专业，分点说明核心要点

    【参考资料】
    {context}

    【用户问题】
    {question}
    """
    prompt = prompt_template.format(context=context, question=question)

    try:
        resp = llm_client.chat.completions.create(
            model=CHAT_MODEL,
            temperature=0.2,
            messages=[{"role": "user", "content": prompt}],
            timeout=15
        )
        answer = resp.choices[0].message.content
    except Exception as e:
        return f"生成答案失败：{str(e)}"

    final_result = f"{answer}\n\n参考来源：{'、'.join(sources)}"
    return final_result


if __name__ == "__main__":
    db = build_knowledge_base()

    # 后续复用库打开注释
    # db = Chroma(
    #     embedding_function=embeddings,
    #     persist_directory=DB_PATH,
    #     collection_name=COLLECTION_NAME
    # )

    test_questions = [
        "DS18B20怎么接线？",
        "ESP32支持哪些开发方式？",
        "5G基站功耗是多少？",
        "西红柿炒鸡蛋怎么做",
    ]

    for q in test_questions:
        print("=" * 50)
        print(f"用户提问：{q}")
        print(rag_chat(db, q))
        print()