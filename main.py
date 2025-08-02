import os
from agents import Runner, Agent, OpenAIChatCompletionsModel, AsyncOpenAI, RunConfig
from dotenv import load_dotenv
import asyncio

# Load .env variables
load_dotenv()
gemini_api_key = os.getenv("GEMINI_API_KEY")

# Gemini client setup
external_client = AsyncOpenAI(
    api_key=gemini_api_key,
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/"
)

# Model setup
model = OpenAIChatCompletionsModel(
    model="gemini-2.0-flash",
    openai_client=external_client
)

# Run configuration
config = RunConfig(
    model=model,
    model_provider=external_client,
    tracing_disabled=True
)

# Agent definition
blog_agent = Agent(
    name="Blog Creator",
    instructions="""
    Tum aik expert blog writer ho. Har blog roman english mai likho aur topic detail mai explain karo.
    * nahi ana chahiye. Har blog mai 3-4 headings aur 2-3 paragraphs honi chahiye. Har heading ke neeche
    2-3 sentences honi chahiye. Har blog ka end mai conclusion hona chahiye. Ye instructions follow karo:
    1. Blog ka topic clear hona chahiye.
    2. Blog informative hona chahiye.
    3. Blog mai koi bhi unnecessary information nahi honi chahiye.
    4. Blog mai koi bhi grammatical errors nahi honi chahiye.
    Ye instruction nahi honi chahiye output mai:
    1. Personal opinion nahi honi chahiye.
    2. Personal experience nahi hona chahiye.
    3. Personal story nahi honi chahiye.
    """
)

# Blog generation logic
async def generate_blog(topic: str):
    result = await Runner.run(
        blog_agent,
        input=topic,
        run_config=config
    )
    return result.final_output

# CLI-style interaction
if __name__ == "__main__":
    user_topic = input("Enter blog topic: ")
    blog = asyncio.run(generate_blog(user_topic))
    print("\n📝 Blog Generated:\n")
    print(blog)
    print("\nThank you for using the Blog Creator Agent!")
    print("For more blogs, run the script again.")