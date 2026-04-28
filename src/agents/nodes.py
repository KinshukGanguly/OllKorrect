from typing import Annotated
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.prebuilt import ToolNode
from ..config import get_llm

def create_agent_node(tools):
    llm = get_llm()
    llm_with_tools = llm.bind_tools(tools)
    
    def agent(state):
        messages = state["messages"]
        response = llm_with_tools.invoke(messages)
        if hasattr(response, "tool_calls") and response.tool_calls:
            fixed_tool_calls = []
            for tool_call in response.tool_calls:
                args = tool_call.get("args", {})
                query = args.get("query", "")
                if isinstance(query, dict):
                    query = query.get("description") or query.get("query") or str(query)
                
                fixed_tool_calls.append({
                    **tool_call,
                    "args": {"query": query}
                })
            
            response.tool_calls = fixed_tool_calls
        
        return {"messages": [response]}
    
    return agent

def create_rewrite_node():
    llm = get_llm()
    
    def rewrite(state):
        messages = state["messages"]
        question = messages[0].content
        
        rewrite_prompt = f"""You are a query rewriter. Your task is to transform the user's question into a more effective search query.
        
Original question: {question}

Rewrite this question to be more search-friendly by:
1. Using more precise terminology
2. Adding relevant keywords
3. Making it clearer and more specific

Return ONLY the rewritten question, nothing else."""

        response = llm.invoke([SystemMessage(content=rewrite_prompt)])
        
        return {"messages": [HumanMessage(content=response.content)]}
    
    return rewrite

def create_generate_node():
    llm = get_llm()
    
    def generate(state):
        messages = state["messages"]
        question = messages[0].content
        
        # Collect context but limit its size
        context_parts = []
        for msg in messages:
            if hasattr(msg, 'content') and isinstance(msg.content, str):
                if msg.content.strip() and msg.content != "..." and msg.content != question:
                    context_parts.append(msg.content[:500])  # limit each chunk
        
        context = "\n\n".join(context_parts[:3])  # max 3 chunks
        
        response = llm.invoke([
            SystemMessage(content="You are a helpful AI assistant. Answer the user's question based on the context provided. Be concise and clear."),
            HumanMessage(content=f"Context:\n{context}\n\nQuestion: {question}\n\nAnswer:")
        ])
        
        print(f"\n🔎 DEBUG response: '{response.content}'")
        
        return {"messages": [response]}
    
    return generate