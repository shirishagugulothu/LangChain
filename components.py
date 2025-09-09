import os
import re
import requests
from typing import Dict, List, Any
from huggingface_hub import InferenceClient
from duckduckgo_search import DDGS
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import Runnable
from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.memory import BaseMemory

class ConversationMemory(BaseMemory):
    """Simple conversation memory to store chat history."""
    
    def __init__(self):
        self.messages: List[Dict[str, str]] = []
    
    def add_user_message(self, message: str):
        self.messages.append({"role": "user", "content": message})
    
    def add_ai_message(self, message: str):
        self.messages.append({"role": "assistant", "content": message})
    
    def get_history(self) -> str:
        if not self.messages:
            return ""
        
        history = ""
        for msg in self.messages[-6:]:  # Keep last 6 messages for context
            role = "Human" if msg["role"] == "user" else "Assistant"
            history += f"{role}: {msg['content']}\n"
        return history
    
    def clear(self):
        self.messages.clear()

class HuggingFaceRunnable(Runnable):
    """LangChain-compatible Hugging Face LLM wrapper."""
    
    def __init__(self, hf_token: str, model: str = "microsoft/DialoGPT-medium"):
        self.client = InferenceClient(token=hf_token)
        self.model = model
    
    def invoke(self, input_data: Dict[str, Any]) -> str:
        try:
            prompt = input_data.get("text", "")
            
            # Try chat completion first
            try:
                response = self.client.chat_completion(
                    messages=[{"role": "user", "content": prompt}],
                    model="microsoft/DialoGPT-medium",
                    max_tokens=500
                )
                return response.choices[0].message.content.strip()
            except:
                # Fallback to text generation
                response = self.client.text_generation(
                    prompt=prompt,
                    model="gpt2",
                    max_new_tokens=200
                )
                return response.strip()
        except Exception as e:
            return f"Sorry, I couldn't generate a response. Error: {str(e)}"

class CalculatorAgent:
    """Agent for basic arithmetic operations."""
    
    @staticmethod
    def is_calculation(query: str) -> bool:
        patterns = [
            r'\b(add|plus|\+)\b',
            r'\b(multiply|times|\*|x)\b',
            r'\d+\s*[\+\*]\s*\d+',
            r'\bsum\s+of\b',
            r'\bproduct\s+of\b'
        ]
        return any(re.search(pattern, query.lower()) for pattern in patterns)
    
    @staticmethod
    def calculate(query: str) -> str:
        try:
            # Extract numbers
            numbers = re.findall(r'\d+', query)
            if len(numbers) < 2:
                return "Please provide at least two numbers for calculation."
            
            nums = [int(n) for n in numbers]
            
            # Determine operation
            query_lower = query.lower()
            if any(word in query_lower for word in ['add', 'plus', '+', 'sum']):
                result = sum(nums)
                return f"The sum of {' + '.join(numbers)} = {result}"
            elif any(word in query_lower for word in ['multiply', 'times', '*', 'x', 'product']):
                result = 1
                for num in nums:
                    result *= num
                return f"The product of {' × '.join(numbers)} = {result}"
            else:
                # Default to addition
                result = sum(nums)
                return f"The sum of {' + '.join(numbers)} = {result}"
                
        except Exception as e:
            return f"Error in calculation: {str(e)}"

class WeatherAgent:
    """Agent for weather information using Tomorrow.io API."""
    
    def __init__(self, api_key: str):
        self.api_key = api_key
        self.base_url = "https://api.tomorrow.io/v4/weather/realtime"
    
    @staticmethod
    def is_weather_query(query: str) -> bool:
        weather_keywords = ['weather', 'temperature', 'temp', 'climate', 'forecast', 'hot', 'cold', 'rain', 'sunny']
        return any(keyword in query.lower() for keyword in weather_keywords)
    
    def get_weather(self, query: str) -> str:
        try:
            # Extract location from query
            location = self._extract_location(query)
            if not location:
                return "Please specify a location for weather information."
            
            if not self.api_key:
                # Mock response for demonstration
                return f"The weather in {location} is Clear with 29°C. (Note: Add your Tomorrow.io API key for real data)"
            
            params = {
                "location": location,
                "apikey": self.api_key
            }
            
            response = requests.get(self.base_url, params=params, timeout=10)
            
            if response.status_code == 200:
                data = response.json()
                temp = data.get('data', {}).get('values', {}).get('temperature', 'N/A')
                conditions = data.get('data', {}).get('values', {}).get('weatherCode', 'Clear')
                return f"The weather in {location} is {conditions} with {temp}°C."
            else:
                return f"Unable to fetch weather data for {location}."
                
        except Exception as e:
            return f"Weather service error: {str(e)}"
    
    def _extract_location(self, query: str) -> str:
        # Simple location extraction - looks for common patterns
        words = query.split()
        prepositions = ['in', 'for', 'at', 'from']
        
        for i, word in enumerate(words):
            if word.lower() in prepositions and i + 1 < len(words):
                return ' '.join(words[i+1:]).rstrip('?.,!').title()
        
        # If no preposition found, try to find city names (basic heuristic)
        for word in words:
            if word.lower() not in ['weather', 'temperature', 'what', 'is', 'the', 'today']:
                return word.title()
        
        return "your location"

class SearchAgent:
    """Agent for web search using DuckDuckGo."""
    
    @staticmethod
    def is_search_query(query: str) -> bool:
        search_keywords = ['search', 'find', 'look up', 'google', 'what is', 'who is', 'tell me about']
        return any(keyword in query.lower() for keyword in search_keywords)
    
    @staticmethod
    def search(query: str) -> str:
        try:
            # Clean query for search
            search_query = re.sub(r'\b(search|find|look up|google)\b', '', query, flags=re.IGNORECASE).strip()
            if not search_query:
                search_query = query
            
            with DDGS() as ddgs:
                results = list(ddgs.text(search_query, max_results=3))
                
                if not results:
                    return "No search results found."
                
                summary = f"Search results for '{search_query}':\n\n"
                for i, result in enumerate(results[:3], 1):
                    title = result.get('title', 'No title')
                    snippet = result.get('body', 'No description')
                    url = result.get('href', '')
                    summary += f"{i}. **{title}**\n{snippet[:150]}...\n{url}\n\n"
                
                return summary.strip()
                
        except Exception as e:
            return f"Search error: {str(e)}"

class ChatAgent:
    """General-purpose chat agent using LangChain pipeline."""
    
    def __init__(self, hf_token: str):
        self.memory = ConversationMemory()
        self.llm = HuggingFaceRunnable(hf_token)
        self.output_parser = StrOutputParser()
        
        # Create prompt template
        self.prompt_template = PromptTemplate(
            input_variables=["history", "question"],
            template="""You are a helpful AI assistant. Have a natural conversation with the user.

Previous conversation:
{history}

Current question: {question}

Response:"""
        )
        
        # Create the chain
        self.chain = self.prompt_template | self.llm | self.output_parser
    
    def get_response(self, query: str) -> str:
        try:
            # Get conversation history
            history = self.memory.get_history()
            
            # Generate response
            response = self.chain.invoke({
                "history": history,
                "question": query
            })
            
            # Update memory
            self.memory.add_user_message(query)
            self.memory.add_ai_message(response)
            
            return response
            
        except Exception as e:
            return f"I apologize, but I encountered an error: {str(e)}"
    
    def clear_memory(self):
        self.memory.clear()

class MasterAgent:
    """Master agent that routes queries to appropriate specialized agents."""
    
    def __init__(self, hf_token: str, weather_api_key: str = None):
        self.calculator_agent = CalculatorAgent()
        self.weather_agent = WeatherAgent(weather_api_key)
        self.search_agent = SearchAgent()
        self.chat_agent = ChatAgent(hf_token)
        self.conversation_history = []
    
    def process_query(self, query: str) -> str:
        """Route query to appropriate agent and return response."""
        
        # Check for calculator queries first
        if self.calculator_agent.is_calculation(query):
            response = self.calculator_agent.calculate(query)
            agent_type = "Calculator"
        
        # Check for weather queries
        elif self.weather_agent.is_weather_query(query):
            response = self.weather_agent.get_weather(query)
            agent_type = "Weather"
        
        # Check for search queries
        elif self.search_agent.is_search_query(query):
            response = self.search_agent.search(query)
            agent_type = "Search"
        
        # Fallback to general chat agent
        else:
            response = self.chat_agent.get_response(query)
            agent_type = "Chat"
        
        # Store in conversation history
        self.conversation_history.append({
            "user": query,
            "bot": response,
            "agent": agent_type
        })
        
        return response
    
    def get_conversation_history(self) -> List[Dict[str, str]]:
        return self.conversation_history
    
    def clear_conversation(self):
        self.conversation_history.clear()
        self.chat_agent.clear_memory()
    
    def export_conversation(self) -> str:
        """Export conversation to text format."""
        if not self.conversation_history:
            return "No conversation to export."
        
        export_text = "Conversation Export\n" + "="*50 + "\n\n"
        
        for i, turn in enumerate(self.conversation_history, 1):
            export_text += f"Turn {i} (Agent: {turn['agent']})\n"
            export_text += f"🧑 User: {turn['user']}\n"
            export_text += f"🤖 Bot: {turn['bot']}\n\n"
        
        return export_text