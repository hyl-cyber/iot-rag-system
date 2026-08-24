# 物联网知识库RAG智能问答系统
基于检索增强生成（RAG）技术的垂直领域智能问答系统，针对物联网技术场景优化，精准解答传感器、开发板、嵌入式开发相关问题。

## 功能特性
- 文档智能切块与向量化持久化存储
- 语义相似度检索，精准匹配知识库内容
- 大模型基于参考资料生成答案，有效减少幻觉
- 答案来源溯源标注，提升回答可信度
- 全链路异常防护，服务稳定运行
- 提供标准HTTP接口，支持快速对接前端

## 技术栈
- **开发语言**：Python 3.10+
- **核心框架**：LangChain、FastAPI
- **向量数据库**：Chroma
- **大模型**：通义千问 qwen-turbo + text-embedding-v3
- **部署方式**：Uvicorn 本地部署

# 物联网RAG问答系统 FastAPI接口项目
> 课程实操项目：将物联网知识库RAG封装为HTTP Web接口，通过FastAPI提供API服务，支持外部程序调用，自带可视化调试页面 `/docs`

## 环境依赖
使用 requirements.txt 管理依赖包
**requirements.txt**
`
fastapi>=0.112.0
uvicorn>=0.30.0
pydantic>=2.8.0
langchain>=0.2.20
langchain-chroma>=0.1.4
langchain-text-splitters>=0.2.4
chromadb>=0.5.5
openai>=1.40.0
requests>=2.32.0
`
## ✅ 快速开始
1. 安装依赖
激活虚拟环境之后执行：
bash
`pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple`
2. 配置 API 密钥
3. 删除旧的 iot_rag_db 文件夹，清除旧向量库
4. 运行构建脚本：物联网知识库RAG问答系统.py，生成向量知识库
5. 构建脚本执行完毕后，必须停止该程序（Chroma SQLite 不能多进程占用）
6. 启动服务
bash `uvicorn rag_api:app --reload` 或者 运行 `rag_api.py（无 reload）`
7. 访问调试文档：http://127.0.0.1:8000/docs

## 项目结构
plaintext
├── data/               # 知识库文档
├── rag_chroma_db/      # 向量数据库持久化文件
├── rag_system.py       # RAG核心逻辑
├── rag_api.py          # Web接口层
└── README.md

# 物联网RAG问答系统 — 全部Bug总结表
> 所有 Bug 均为本人项目实操真实报错，格式：**英文报错信息 + 中文问题 + 原因 + 解决方案**

| 序号 | 英文报错/现象 | 中文问题 | 报错原因 | 最终解决方案 |
|-----|--------------|---------|----------|-------------|
| 1 | `openai.BadRequestError: 400 InternalError.Algo.InvalidParameter` | 向量接口400参数错误，批量向量化失败 | DashScope OpenAI兼容模式存在**批量Bug**，一次性传入多段文本直接报错 | 放弃 `OpenAIEmbeddings`，改用**原生DashScope自定义Embedding**，并且逐条单条调用，禁用批量 |
| 2 | `TypeError: Can't instantiate abstract class DashScopeEmbedding without an implementation for abstract method 'embed_documents'` | 无法实例化向量类，缺少抽象方法 | 粘贴代码缩进错误，`embed_documents` 跑到类**外部**，不满足LangChain规范 | 重新替换完整规范的 DashScopeEmbedding 类，保证两个方法（embed_query、embed_documents）都在class内部 |
| 3 | `<br>文件占用：`chroma.sqlite3 cannot access` | 向量数据库被占用、无法读写 | Chroma底层是SQLite，**只能单进程访问**；uvicorn reload残留进程、崩溃遗留锁文件 | 1.结束所有python进程<br>2.删除`wal`、`shm<br>3.禁止使用`--re<br>4.构建脚本跑完必须关闭再启动API |
| 4 | 接口提问**无报错但永远没答案**、返回：`知识库暂无相关内容` | RAG检索匹配不到内容，问答失效 | **入库向量方式 和 查询向量方式不一致<br>入库=<br>查询=<br>向量不匹配导致相似度为0 | 统一改成**全部逐条单条请求**，构建脚本、API脚本的Embedding代码完全一致 |
| 5 | 运行uvicorn出现大量 `multiprocessing` 报错、服务无限重启 | 日志一堆进程错误，看不到真实报错 | Windows 下 `--reload` 热重载多进程冲突，屏蔽真实错误 | 彻底不用 `--reload`，全程使用 `python rag_api.py` 直接运行 |
| 6 | 向量库构建成功，API加载不到知识库 | 数据库存在但读不到数据 | **集合名/路径<br>构建：`iot_know<br>读取：`iot_rag_db`<br>名称不一致完全读不到库 | 全局统一<br>`DB_PATH = "./iot_rag_db<br>`COLLECTION_NAME = "iot_rag_db"` |
| 7 | 代码明明一样，但新旧向量库不兼容 | 检索错乱、匹配异常 | **两种Embedding生成的向量维度/数值不同**，不能混用 | 每次更换Embedding方式，必须**删除iot_rag_db重新构建** |
| 8 | FastAPI 404 Not Found | 打开接口地址页面找不到资源 | 访问路径错误、混淆首页和 /docs 文档地址 | 固定测试地址：`http://127.0.0.1:8000/docs` |

## 调试经验
> - Windows使用uvicorn开发，接口行为异常**优先排查残留Python后台进程**，不要反复修改代码。
> - FastAPI Swagger接口调试，优先使用浏览器无痕窗口，规避页面缓存干扰。
> - 第三方API密钥务必做`.strip()`清洗，复制密钥尽量不要手动修改。
> - 复杂项目排错技巧：业务报错时编写极简测试代码，剥离数据库、网络请求，把接口框架调试正常后，再逐步叠加业务代码。

# 项目最终避坑核心总结
1. **绝对不能混用 OpenAIEmbeddings 和 DashScopeEmbedding**
2. **入库、查询向量逻辑必须完全一致（逐条！！）**
3. **Chroma 不支持多进程、不支持热重载 reload**
4. **集合名、路径必须全局一模一样**
5. **批量 Embedding 必报错，只能单条循环调用**

