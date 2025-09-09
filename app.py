import streamlit as st
import os
from dotenv import load_dotenv
from components import MasterAgent

# Load environment variables
load_dotenv()

# Page configuration
st.set_page_config(
    page_title="LangChain Multi-Agent Assistant",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

def initialize_session_state():
    """Initialize session state variables."""
    if 'master_agent' not in st.session_state:
        st.session_state.master_agent = None
    if 'conversation_history' not in st.session_state:
        st.session_state.conversation_history = []
    if 'initialized' not in st.session_state:
        st.session_state.initialized = False

def setup_sidebar():
    """Setup sidebar for API keys and configuration."""
    st.sidebar.title("🔧 Configuration")
    
    # Hugging Face Token
    hf_token = st.sidebar.text_input(
        "Hugging Face Token",
        type="password",
        help="Get your token from https://huggingface.co/settings/tokens"
    )
    
    # Weather API Key (optional)
    weather_key = st.sidebar.text_input(
        "Tomorrow.io API Key (Optional)",
        type="password",
        help="Get your key from https://app.tomorrow.io/"
    )
    
    # Initialize button
    if st.sidebar.button("Initialize Assistant", type="primary"):
        if hf_token:
            try:
                st.session_state.master_agent = MasterAgent(
                    hf_token=hf_token,
                    weather_api_key=weather_key if weather_key else None
                )
                st.session_state.initialized = True
                st.sidebar.success("✅ Assistant initialized successfully!")
            except Exception as e:
                st.sidebar.error(f"❌ Initialization failed: {str(e)}")
        else:
            st.sidebar.error("❌ Please provide a Hugging Face token")
    
    # Agent capabilities info
    with st.sidebar.expander("🤖 Agent Capabilities"):
        st.write("""
        **Calculator Agent:**
        - Addition and multiplication
        - Examples: "Add 5 and 7", "Multiply 3 by 4"
        
        **Weather Agent:**
        - Real-time weather data
        - Examples: "Weather in London", "Temperature in Tokyo"
        
        **Search Agent:**
        - Web search via DuckDuckGo
        - Examples: "Search Python tutorials", "Find LangChain docs"
        
        **Chat Agent:**
        - General conversation
        - Fallback for unmatched queries
        """)
    
    return st.session_state.initialized

def display_chat_interface():
    """Display the main chat interface."""
    st.title("🤖 LangChain Multi-Agent Conversational Assistant")
    
    # Chat container
    chat_container = st.container()
    
    with chat_container:
        # Display conversation history
        if st.session_state.conversation_history:
            for turn in st.session_state.conversation_history:
                # User message
                with st.chat_message("user", avatar="🧑"):
                    st.write(turn["user"])
                
                # Bot response with agent indicator
                with st.chat_message("assistant", avatar="🤖"):
                    st.write(turn["bot"])
                    st.caption(f"*Handled by: {turn['agent']} Agent*")
    
    # Chat input
    user_input = st.chat_input("Type your message here...", disabled=not st.session_state.initialized)
    
    if user_input and st.session_state.initialized:
        # Add user message to display
        with st.chat_message("user", avatar="🧑"):
            st.write(user_input)
        
        # Get response from master agent
        with st.chat_message("assistant", avatar="🤖"):
            with st.spinner("Thinking..."):
                response = st.session_state.master_agent.process_query(user_input)
            st.write(response)
            
            # Determine which agent was used (simple heuristic)
            agent_used = "Chat"
            if any(word in user_input.lower() for word in ['add', 'multiply', '+', '*', 'sum', 'product']):
                agent_used = "Calculator"
            elif any(word in user_input.lower() for word in ['weather', 'temperature', 'climate']):
                agent_used = "Weather"
            elif any(word in user_input.lower() for word in ['search', 'find', 'look up']):
                agent_used = "Search"
            
            st.caption(f"*Handled by: {agent_used} Agent*")
        
        # Update conversation history
        st.session_state.conversation_history = st.session_state.master_agent.get_conversation_history()
        st.rerun()

def setup_control_buttons():
    """Setup control buttons for chat management."""
    col1, col2, col3 = st.columns([1, 1, 2])
    
    with col1:
        if st.button("🗑️ Clear Chat", disabled=not st.session_state.initialized):
            if st.session_state.master_agent:
                st.session_state.master_agent.clear_conversation()
                st.session_state.conversation_history = []
                st.rerun()
    
    with col2:
        if st.button("📥 Export Chat", disabled=not st.session_state.initialized or not st.session_state.conversation_history):
            if st.session_state.master_agent:
                export_text = st.session_state.master_agent.export_conversation()
                st.download_button(
                    label="💾 Download Conversation",
                    data=export_text,
                    file_name="conversation_export.txt",
                    mime="text/plain"
                )

def main():
    """Main application function."""
    initialize_session_state()
    
    # Setup sidebar and check initialization
    is_initialized = setup_sidebar()
    
    if not is_initialized:
        st.info("👈 Please configure your API keys in the sidebar to get started!")
        st.markdown("""
        ## Welcome to LangChain Multi-Agent Assistant!
        
        This assistant uses multiple specialized agents to handle different types of queries:
        
        - **🔢 Calculator Agent** - For arithmetic operations
        - **🌤️ Weather Agent** - For weather information  
        - **🔍 Search Agent** - For web searches
        - **💬 Chat Agent** - For general conversation
        
        **Setup Instructions:**
        1. Get a free Hugging Face token from [here](https://huggingface.co/settings/tokens)
        2. Optionally, get a Tomorrow.io API key for real weather data
        3. Enter your tokens in the sidebar
        4. Click "Initialize Assistant" to start chatting!
        """)
    else:
        # Main chat interface
        display_chat_interface()
        
        # Control buttons
        setup_control_buttons()
        
        # Example queries
        with st.expander("💡 Example Queries"):
            st.markdown("""
            **Calculator Examples:**
            - "Add 15 and 25"
            - "Multiply 7 by 8"
            - "What's the sum of 10, 20, and 30?"
            
            **Weather Examples:**
            - "What's the weather in New York?"
            - "Temperature in Mumbai"
            - "Weather forecast for London"
            
            **Search Examples:**
            - "Search for LangChain tutorials"
            - "Find information about Python"
            - "Look up machine learning basics"
            
            **General Chat Examples:**
            - "Tell me a joke"
            - "Explain quantum computing"
            - "What are your capabilities?"
            """)

if __name__ == "__main__":
    main()