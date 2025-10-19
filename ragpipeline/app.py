import os
from dotenv import load_dotenv
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.chains import RetreivalQA
from langchain.agents import AgentExecutor,create_react_agent
from langchain import hub
from langchain_groq import ChatGroq
import os
import requests
from langchain_community.tools.tavily_search import TavilySearchResults
from langchain_community.document_loaders import WebBaseLoader

load_dotenv()

@tool
def currency_converter(base_currency:str,target_currency:str,amount:float)->str:
    """
    Converts an amount from a base currency to a target currency
    """
    api_key = os.getenv("EXCHANGERATE_API_KEY")
    url = f"https://v6.exchangerate-api.com/v6/{api_key}/pair/{base_currency}/{target_currency}/{amount}"
    try:
        response = requests.get(url)
        response.raise_for_status()
        data = response.json()
        if data.get("result") == "error":
            return f"Error: {data.get('error-type', 'Could not convert currency.')}"
        converted_amount = data.get("conversion_result")
        return f"{amount} {base_currency.upper()} is equal to {converted_amount:.2f} {target_currency.upper()}."
    except requests.exceptions.RequestException as e:
        return f"Error: Could not connect to currency service. {e}"
    except KeyError:
        return "Error: Could not parse currency conversion data."

@tool
def local_time_finder():
    pass
# Search tool mainly to get data about real time public transport options and any events
search_tool = TavilySearchResults(max_results=2)
search_tool.name="web_search"
search_tool.description = "A search engine for finding real-time information on the internet, including public transport directions, opening hours, and current events."


@tool
def get_weather(city:str)->str:
    """
    Outputs the current weather of a city when the input is a city name
    """
    api_key = os.getenv("OPENWEATHER_API_KEY")
    url = f"http://api.openweathermap.org/data/2.5/weather?q={city}&appid={api_key}&units=metric"
    try:
        response = requests.get(url)
        response.raise_for_status()
        data = response.json()
        if data.get("cod") != 200:
            return f"Error:{data.get('message','Could not retrieve weather')}"
        # Extracting and formatting the weather information
        weather_desc = data['weather'][0]['description']
        temp = data['main']['temp']
        feels_like = data['main']['feels_like']
        humidity = data['main']['humidity']
        
        return (f"The current weather in {city} is {weather_desc}. "
                f"The temperature is {temp}°C, but it feels like {feels_like}°C. "
                f"The humidity is {humidity}%.")
    

    except requests.exceptions.RequestException as e:
        return f"Error: Could not connect to weather service. {e}"
    except KeyError:
        return f"Error: Could not parse weather data for {city}."




#create docs( ie travel guide content)
travel_guide_content = [
    # Document 1: A deep dive into dining etiquette across cultures
    """
    Title: A Traveler's Guide to Global Dining Etiquette
    
    Dining customs vary wildly around the world and understanding them can greatly enhance your travel experience. 
    In many East Asian countries like Japan and China, slurping noodles is a sign of enjoyment, not rudeness. Chopsticks should never be stuck upright in a bowl of rice, as this resembles a funeral rite. 
    In Western Europe, the fork and knife are kept in hand throughout the meal; the fork in the left and the knife in the right. It's considered polite to keep your hands visible on the table rather than in your lap.
    In the Middle East and parts of India, it is crucial to eat only with your right hand, as the left hand is traditionally considered unclean. Finally, tipping culture is complex: in the United States, 15-20% is expected. In much of Europe, a small service charge is often included, and rounding up the bill is common. In Japan, tipping is not expected and may even be considered rude.
    """,

    # Document 2: A guide to backpacking in Southeast Asia
    """
    Title: Essential Tips for Backpacking in Southeast Asia
    
    Southeast Asia (SEA) is a backpacker's paradise, but it has its own unique customs. 
    Bargaining is a common practice in markets, but always do so with a smile and a friendly attitude; it should be a lighthearted exchange, not an aggressive negotiation. When visiting temples and religious sites, which are plentiful, always dress modestly. This means covering your shoulders and knees. Many temples offer sarongs for rent if you are unprepared.
    Transportation is an adventure in itself. Tuk-tuks and moto-taxis are common, but always agree on a price before you start your journey. For longer distances, overnight buses and trains are a cheap and effective way to travel between cities.
    A key cultural concept to understand is 'saving face.' Causing public embarrassment or confrontation is highly frowned upon. Always remain calm and polite, even if you are frustrated, as this will lead to a much better outcome.
    """,

    # Document 3: A deep dive into social norms in Japan
    """
    Title: Understanding Social Harmony and Etiquette in Japan
    
    Japanese culture places a strong emphasis on group harmony, respect, and politeness, which can be observed in daily life. 
    Bowing is a fundamental part of greeting, apologizing, and showing gratitude; the depth of the bow depends on the situation and social status. 
    Public transportation is remarkably quiet. It is considered rude to speak loudly or talk on your phone while on a train or bus. 
    Removing your shoes before entering a home, a traditional ryokan, or even some restaurants and temples is a strict custom; you will usually be provided with slippers. 
    Gift-giving is also an important ritual, where the presentation and wrapping of the gift are often as important as the gift itself. It should be given and received with both hands. This attention to detail is part of 'omotenashi,' the Japanese concept of wholehearted hospitality.
    """,

    # Document 4: A guide to navigating different types of travel accommodation
    """
    Title: How to Choose Your Accommodation: Hostels, Hotels, and Homestays
    
    The type of accommodation you choose can define your trip. 
    Hostels are ideal for budget and solo travelers looking for a social atmosphere. They typically offer dormitory-style beds and communal areas like kitchens and lounges, making it easy to meet other people. 
    Hotels offer more privacy and comfort, with amenities like private bathrooms, daily housekeeping, and services like a concierge. They are a great option for couples, families, or business travelers.
    Homestays or platforms like Airbnb offer a more local experience, allowing you to stay in a local's home. This can provide unique cultural insights and access to amenities like a full kitchen. 
    When choosing, consider your travel style: if you want to meet people, choose a hostel. If you want comfort and service, choose a hotel. If you want an authentic, local experience, a homestay is your best bet.
    """,
    
    # Document 5: A guide to different travel styles
    """
    Title: What's Your Travel Style? Flashpacker vs. Backpacker vs. Luxury Traveler
    
    Understanding your travel style helps in planning a trip that you'll truly enjoy.
    The Backpacker is typically on a tight budget, prioritizing long-term travel and experiences over comfort. They often stay in hostels, eat street food, and use public transport. The goal is to stretch money as far as possible.
    The Luxury Traveler prioritizes comfort, convenience, and high-end experiences. They stay in five-star hotels, dine at renowned restaurants, take private tours, and prefer taxis or private cars over public transport.
    A growing middle ground is the Flashpacker. They have a budget that's larger than a backpacker's but still value authentic experiences. They might stay in a private room in a stylish hostel, mix street food with a few nice restaurant meals, and use a combination of public transport and occasional ride-sharing services. They carry modern tech and value both experience and a good night's sleep.
    """
    
    # Document 1: General travel style advice
    """
    Title: Tips for the Solo Traveler
    Advice: When traveling alone, prioritize safety by sharing your itinerary with someone back home. 
    Stay in hostels or social guesthouses to meet other travelers. 
    Don't be afraid to eat alone; it's a great opportunity to people-watch. 
    Always have a charged power bank and download offline maps for your destination.
    """,

    # Document 2: A universal skill
    """
    Title: How to Find the Best Local Food in Any City
    Technique: Avoid tourist traps by walking at least four blocks away from major landmarks before looking for a restaurant. 
    Look for places with menus in the local language and where you can see locals eating. 
    Street food stalls are often a fantastic and cheap option for authentic cuisine. 
    Ask your hotel staff or hostel receptionist for their personal favorite spots.
    """,
    
    # Document 3: Budgeting advice
    """
    Title: A Guide to Budget Backpacking
    Tips: The key to budget backpacking is prioritizing your spending. 
    Save money on accommodation by staying in hostels. 
    Utilize public transportation instead of taxis. 
    Look for free activities like walking tours, parks, and museums with free admission days. 
    Eating at local markets is almost always cheaper than restaurants.
    """,

    # Document 4: Transportation advice
    """
    Title: Understanding European Train Travel
    Guide: Europe's train network is extensive and efficient. 
    For long distances, book tickets in advance for cheaper fares, especially for high-speed trains like the TGV in France or ICE in Germany. 
    For regional travel, tickets are often a fixed price. 
    A Eurail pass can be cost-effective if you're taking many long journeys, but always compare the cost against individual tickets.
    """
]




def create_rag_tool():
    # Using HuggingFaceEmbeddings
    embeddings = HuggingFaceEmbeddings(model_name = "sentence-transformers/all-MiniLM-L6-v2")
    #Split documents and create the FAISS vector store
    text_splitter = RecursiveCharacterTextSplitter(chunk_size = 500,chunk_overlap = 50)
    docs = text_splitter.create_documents(trave_guide_content)
    vectorstore = FAISS.from_documents(docs,embeddings)

    # Using the LLM
    llm = ChatGroq(temperature = 0,model_name = "llama3-8b-8192")
    # Creating the retrieval chain
    retreival_chain = RetreivalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever = vectorstore.as_retriever()
    )
    return retrieval_chain


rag_chain = create_rag_tool()
@tool
def travel_guide_retiever(query:str)->str:
    return rag_chain.invoke({"query":query})['result']

def main():
    tools = [currency_converter,local_time_finder,search_tool,travel_guide_retriever]
    prompt = hub.pull("hwchase17/react-chat")
    llm = ChatGroq(temperature=0, model_name="llama3-8b-8192")

    # Create the agent by combining the llm, tools and prompt
    agent = create_react_agent(llm,tools,prompt)
    agent_executor = AgentExecutor(
        agent = agent,
        tools = tools,
        verbose = True
        handle_parsing_errors = True
    )


# Streamlit front end
import streamlit as st
st.title("AI TRAVEL ASSISTANT")
st.caption("Your smart companion for planning your upcoming adventure")
#Initialise the agent
agent_executor = setup_agent()
#Initialise chat history in session state
if "messages" not in st.session_state:
    st.session_state.messages = [{"role":"assistant","content":"Hello! How can I help you plan your trip today?"}]
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
if prompt:= st.chat_input("Ask me about a destination,flights , or travel tips.."):
    #Add user message to chat history
    st.session_state.messages.append({"role":"user","content":prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
    # Get assistant response
    with st.chat_message("assistant"):
        with st.spinner("Thinking.."):
            chat_history = []
            for msg in st.session_state.messages[:-1]:
                if msg["role"] == "user":
                    chat_history.append(HumanMessage(content=msg["content"]))
                elif msg["role"] == "assistant":
                    chat_history.append(AIMessage(content=msg["content"]))
            response = agent_executor.invoke({
                "input":prompt,
                "chat_history":chat_history
            })
            response_content = response['output']
            st.markdown(response_content)
        st.session_state.messages.append({"role": "assistant", "content": response_content})





