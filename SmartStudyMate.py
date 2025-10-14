# Tools
from langchain.chains import LLMMathChain
from langchain.utilities import SerpAPIWrapper
# Memory
from langchain.memory import ConversationBufferWindowMemory
# Prompts
from langchain.prompts import PromptTemplate
from typing import Any, Union
# VectorStore
from langchain_community.vectorstores import FAISS
from langchain.chains import RetrievalQA
from langchain.docstore.document import Document
# Agents
from langchain.agents import Tool, initialize_agent, AgentType
# Gemini Imports
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_google_genai import GoogleGenerativeAIEmbeddings
import os


GEMINI_API_KEY = 'REMOVED'
SERPAPI_KEY='REMOVED'

llm = ChatGoogleGenerativeAI(
    model="gemini-2.0-flash",   
    temperature=0.4,
    google_api_key=GEMINI_API_KEY
)

template = """
You are a friendly study assistant helping the user learn history, math and other general knowledge.
Use the appropriate tool based on the question.

Conversation so far:
{chat_history}

Tools you can use:
- Math: solve arithmetic or equations
- Search: find latest information online
- History: answer history questions from documents

User: {user_input}
Assistant:
"""
prompt = PromptTemplate(
    input_variables = ['chat_history','input'],
    template = template
)



math_chain = LLMMathChain(llm=llm, verbose=True)
search = SerpAPIWrapper(serpapi_api_key=SERPAPI_KEY)

history_docs = []
filepath = './'

for filename in os.listdir(filepath):
    if filename.endswith('.txt'):
        with open(os.path.join(filepath,filename), 'r', encoding='utf-8') as file:
            content = file.read()
            history_docs.append(Document(page_content=content, metadata={"source": filename}))

embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001", google_api_key=GEMINI_API_KEY)
vectorstore = FAISS.from_documents(history_docs, embeddings)
vectorstore.save_local("faiss_index")
retrieval = RetrievalQA.from_chain_type(llm=llm, chain_type="stuff", retriever=vectorstore.as_retriever(), return_source_documents=False)


math_tool = Tool(
    name="Math",
    func=math_chain.run,
    description="Solve math expressions. Example: 2 + 2 * 3"
)
search_tool = Tool(
    name="Search",
    func=search.run,
    description="Useful for when you need to answer questions about current events or find specific information online."
)

history_tool = Tool(
    name="History",
    func=retrieval.run,
    description="Useful for when you need to answer questions about your personal history. The input to this tool should be a fully formed question."
)

memory = ConversationBufferWindowMemory(
    memory_key="chat_history",    
    input_key="input",       
    k=3,                          
    return_messages=True          
)
tools = [math_tool, search_tool, history_tool]
agent = initialize_agent(tools, llm, agent=AgentType.ZERO_SHOT_REACT_DESCRIPTION, memory=memory, verbose=True)


while True:
    print("🤖 StudyMate Ready! Type 'exit' to quit.")
    user = input("You: ")
    if user.lower() == 'exit':
        print("Goodbye!")
        break
    else:
        response = agent.run(user)
        print(f"StudyMate: {response}")
