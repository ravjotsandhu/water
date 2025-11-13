"""
Social Media Manager Flow Example: Multi-Platform Content Creation

This example demonstrates a sophisticated social media management workflow using
Google's Generative AI (Gemini). It shows how to:
- Analyze business/topic context
- Generate platform-specific content in parallel (Twitter/X, LinkedIn, Instagram)
- Aggregate results into a comprehensive content calendar

Requirements:
pip install water-ai google-generativeai
"""

import asyncio
import os
from typing import Dict, Any, Optional
from pydantic import BaseModel, Field
from water import Flow, create_task

# Import Google Generative AI
try:
    import google.generativeai as genai
except ImportError:
    print("Please install google-generativeai: pip install google-generativeai")
    exit(1)


# --- Pydantic Schemas ---
class ContentRequest(BaseModel):
    """Input schema for social media content generation."""
    topic: str = Field(..., description="The topic or business context for content creation")
    target_audience: Optional[str] = Field(
        default="general audience",
        description="Target audience for the content"
    )
    tone: Optional[str] = Field(
        default="professional and engaging",
        description="Tone of voice for the content"
    )
    brand_name: Optional[str] = Field(
        default=None,
        description="Brand name to include in posts"
    )


class ContextAnalysis(BaseModel):
    """Analysis of the content topic and strategy."""
    topic: str
    key_themes: list[str] = Field(description="Main themes to cover")
    content_angles: list[str] = Field(description="Different angles for platform-specific content")
    hashtag_suggestions: list[str] = Field(description="Relevant hashtags")
    call_to_action: str = Field(description="Recommended call-to-action")


class TwitterPost(BaseModel):
    """Twitter/X post content."""
    platform: str = "twitter"
    content: str = Field(description="Tweet content (max 280 characters)")
    hashtags: list[str] = Field(description="Relevant hashtags")
    thread: Optional[list[str]] = Field(
        default=None,
        description="Additional tweets if content requires a thread"
    )


class LinkedInPost(BaseModel):
    """LinkedIn post content."""
    platform: str = "linkedin"
    headline: str = Field(description="Attention-grabbing headline")
    content: str = Field(description="Professional post content")
    hashtags: list[str] = Field(description="Relevant professional hashtags")


class InstagramPost(BaseModel):
    """Instagram post content."""
    platform: str = "instagram"
    caption: str = Field(description="Engaging Instagram caption")
    hashtags: list[str] = Field(description="Relevant Instagram hashtags")
    image_prompt: str = Field(description="AI image generation prompt for the post")


class SocialMediaContent(BaseModel):
    """Aggregated social media content for all platforms."""
    twitter: TwitterPost
    linkedin: LinkedInPost
    instagram: InstagramPost


class ContentCalendar(BaseModel):
    """Final content calendar output."""
    topic: str
    analysis: ContextAnalysis
    content: SocialMediaContent
    ready_to_publish: bool


# --- Initialize Gemini ---
def get_gemini_model():
    """Initialize and return Gemini model."""
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise ValueError(
            "GOOGLE_API_KEY environment variable not set. "
            "Get your API key from https://makersuite.google.com/app/apikey"
        )

    genai.configure(api_key=api_key)
    return genai.GenerativeModel('gemini-pro')


# --- Task Execution Functions ---
def analyze_content_context(params: Dict[str, Any], context) -> Dict[str, Any]:
    """
    Task 1: Analyze the topic and create a content strategy.
    This runs first to inform platform-specific content generation.
    """
    request = params["input_data"]
    model = get_gemini_model()

    prompt = f"""
    Analyze the following topic for a social media content strategy:

    Topic: {request['topic']}
    Target Audience: {request.get('target_audience', 'general audience')}
    Tone: {request.get('tone', 'professional and engaging')}

    Provide:
    1. 3-5 key themes to emphasize
    2. 3-4 different content angles for various platforms
    3. 5-8 relevant hashtags
    4. A compelling call-to-action

    Format your response as JSON with keys: key_themes (array), content_angles (array),
    hashtag_suggestions (array), call_to_action (string).
    """

    response = model.generate_content(prompt)

    # Parse the response (in production, add better error handling)
    try:
        import json
        # Extract JSON from response
        content = response.text
        # Try to find JSON in the response
        start = content.find('{')
        end = content.rfind('}') + 1
        if start != -1 and end > start:
            json_str = content[start:end]
            result = json.loads(json_str)
        else:
            # Fallback if no JSON found
            result = {
                "key_themes": ["Innovation", "Growth", "Community"],
                "content_angles": ["Educational", "Inspirational", "Behind-the-scenes"],
                "hashtag_suggestions": ["#Innovation", "#Technology", "#Business"],
                "call_to_action": "Learn more and join the conversation!"
            }
    except Exception as e:
        print(f"Warning: Could not parse JSON response: {e}")
        result = {
            "key_themes": ["Innovation", "Growth", "Community"],
            "content_angles": ["Educational", "Inspirational", "Behind-the-scenes"],
            "hashtag_suggestions": ["#Innovation", "#Technology", "#Business"],
            "call_to_action": "Learn more and join the conversation!"
        }

    return {
        "topic": request['topic'],
        **result
    }


def generate_twitter_content(params: Dict[str, Any], context) -> Dict[str, Any]:
    """
    Parallel Task 1: Generate Twitter/X content.
    Optimized for brevity and engagement.
    """
    analysis = context.get_task_output("analyze")
    model = get_gemini_model()

    prompt = f"""
    Create a Twitter/X post about: {analysis['topic']}

    Key themes: {', '.join(analysis['key_themes'])}
    Call-to-action: {analysis['call_to_action']}

    Requirements:
    - Maximum 280 characters
    - Engaging and concise
    - Include 2-3 relevant hashtags from: {', '.join(analysis['hashtag_suggestions'])}
    - Professional yet conversational tone

    If the content is complex, also provide 2-3 additional tweets for a thread.

    Format as JSON with keys: content (main tweet), hashtags (array), thread (array, optional).
    """

    response = model.generate_content(prompt)

    try:
        import json
        content = response.text
        start = content.find('{')
        end = content.rfind('}') + 1
        if start != -1 and end > start:
            result = json.loads(content[start:end])
        else:
            result = {
                "content": f"Excited to share insights on {analysis['topic']}! {analysis['hashtag_suggestions'][0]} {analysis['hashtag_suggestions'][1]}",
                "hashtags": analysis['hashtag_suggestions'][:3],
                "thread": None
            }
    except:
        result = {
            "content": f"Excited to share insights on {analysis['topic']}!",
            "hashtags": analysis['hashtag_suggestions'][:3],
            "thread": None
        }

    return {
        "platform": "twitter",
        **result
    }


def generate_linkedin_content(params: Dict[str, Any], context) -> Dict[str, Any]:
    """
    Parallel Task 2: Generate LinkedIn content.
    Optimized for professional networking and thought leadership.
    """
    analysis = context.get_task_output("analyze")
    model = get_gemini_model()

    prompt = f"""
    Create a LinkedIn post about: {analysis['topic']}

    Key themes: {', '.join(analysis['key_themes'])}
    Content angles: {', '.join(analysis['content_angles'])}
    Call-to-action: {analysis['call_to_action']}

    Requirements:
    - Professional and insightful tone
    - 150-300 words
    - Start with an attention-grabbing headline
    - Include relevant insights or statistics if applicable
    - 3-5 professional hashtags from: {', '.join(analysis['hashtag_suggestions'])}
    - End with the call-to-action

    Format as JSON with keys: headline (string), content (string), hashtags (array).
    """

    response = model.generate_content(prompt)

    try:
        import json
        content = response.text
        start = content.find('{')
        end = content.rfind('}') + 1
        if start != -1 and end > start:
            result = json.loads(content[start:end])
        else:
            result = {
                "headline": f"Insights on {analysis['topic']}",
                "content": f"In today's evolving landscape, {analysis['topic']} is becoming increasingly important. Here are key insights...\n\n{analysis['call_to_action']}",
                "hashtags": analysis['hashtag_suggestions'][:5]
            }
    except:
        result = {
            "headline": f"Insights on {analysis['topic']}",
            "content": f"In today's evolving landscape, {analysis['topic']} is becoming increasingly important.",
            "hashtags": analysis['hashtag_suggestions'][:5]
        }

    return {
        "platform": "linkedin",
        **result
    }


def generate_instagram_content(params: Dict[str, Any], context) -> Dict[str, Any]:
    """
    Parallel Task 3: Generate Instagram content.
    Optimized for visual storytelling and engagement.
    """
    analysis = context.get_task_output("analyze")
    model = get_gemini_model()

    prompt = f"""
    Create an Instagram post about: {analysis['topic']}

    Key themes: {', '.join(analysis['key_themes'])}
    Call-to-action: {analysis['call_to_action']}

    Requirements:
    - Engaging and visual-friendly caption
    - Use emojis appropriately
    - Include 8-12 relevant hashtags from: {', '.join(analysis['hashtag_suggestions'])} (and add more creative ones)
    - Create an AI image generation prompt for the visual
    - End with call-to-action

    Format as JSON with keys: caption (string), hashtags (array), image_prompt (detailed prompt for AI image generation).
    """

    response = model.generate_content(prompt)

    try:
        import json
        content = response.text
        start = content.find('{')
        end = content.rfind('}') + 1
        if start != -1 and end > start:
            result = json.loads(content[start:end])
        else:
            result = {
                "caption": f"✨ Exploring {analysis['topic']} ✨\n\n{analysis['call_to_action']}",
                "hashtags": analysis['hashtag_suggestions'] + ["#ContentCreation", "#SocialMedia"],
                "image_prompt": f"Professional, modern image representing {analysis['topic']}, clean design, vibrant colors"
            }
    except:
        result = {
            "caption": f"✨ Exploring {analysis['topic']} ✨\n\n{analysis['call_to_action']}",
            "hashtags": analysis['hashtag_suggestions'] + ["#ContentCreation", "#SocialMedia"],
            "image_prompt": f"Professional image representing {analysis['topic']}"
        }

    return {
        "platform": "instagram",
        **result
    }


def aggregate_content(params: Dict[str, Any], context) -> Dict[str, Any]:
    """
    Final Task: Aggregate all platform-specific content into a content calendar.
    """
    parallel_results = params["input_data"]
    analysis = context.get_task_output("analyze")

    return {
        "topic": analysis['topic'],
        "analysis": analysis,
        "content": parallel_results,
        "ready_to_publish": True
    }


# --- Create Water Tasks ---
analyze_task = create_task(
    id="analyze",
    description="Analyze content context and create strategy",
    input_schema=ContentRequest,
    output_schema=ContextAnalysis,
    execute=analyze_content_context
)

twitter_task = create_task(
    id="twitter",
    description="Generate Twitter/X content",
    input_schema=ContextAnalysis,
    output_schema=TwitterPost,
    execute=generate_twitter_content
)

linkedin_task = create_task(
    id="linkedin",
    description="Generate LinkedIn content",
    input_schema=ContextAnalysis,
    output_schema=LinkedInPost,
    execute=generate_linkedin_content
)

instagram_task = create_task(
    id="instagram",
    description="Generate Instagram content",
    input_schema=ContextAnalysis,
    output_schema=InstagramPost,
    execute=generate_instagram_content
)

aggregate_task = create_task(
    id="aggregate",
    description="Aggregate all content into calendar",
    input_schema=SocialMediaContent,
    output_schema=ContentCalendar,
    execute=aggregate_content
)


# --- Create and Register the Social Media Flow ---
social_media_flow = Flow(
    id="social_media_manager",
    description="Multi-platform social media content generation using Google Gemini"
)

# First analyze the context, then generate platform-specific content in parallel,
# finally aggregate into a content calendar
social_media_flow.then(analyze_task)\
    .parallel([twitter_task, linkedin_task, instagram_task])\
    .then(aggregate_task)\
    .register()


# --- Main Execution ---
async def main():
    """
    Run the social media manager flow.

    Before running, set your Google API key:
    export GOOGLE_API_KEY="your-api-key-here"

    Get your API key from: https://makersuite.google.com/app/apikey
    """

    # Example content request
    request = {
        "topic": "The future of AI-powered multi-agent systems and their impact on business automation",
        "target_audience": "Tech professionals and business leaders",
        "tone": "Professional, innovative, and thought-provoking",
        "brand_name": "Water AI"
    }

    print("\n" + "="*80)
    print("🚀 Social Media Manager Flow - Powered by Google Gemini 🚀")
    print("="*80 + "\n")
    print(f"Topic: {request['topic']}")
    print(f"Target Audience: {request['target_audience']}")
    print(f"Tone: {request['tone']}\n")

    try:
        result = await social_media_flow.run(request)

        print("\n" + "="*80)
        print("📱 Content Calendar Generated Successfully! 📱")
        print("="*80 + "\n")

        # Display results
        print("📊 CONTENT ANALYSIS")
        print("-" * 80)
        print(f"Topic: {result['topic']}")
        print(f"Key Themes: {', '.join(result['analysis']['key_themes'])}")
        print(f"Call-to-Action: {result['analysis']['call_to_action']}\n")

        print("🐦 TWITTER/X POST")
        print("-" * 80)
        print(result['content']['twitter']['content'])
        print(f"Hashtags: {' '.join(result['content']['twitter']['hashtags'])}")
        if result['content']['twitter'].get('thread'):
            print("Thread:")
            for i, tweet in enumerate(result['content']['twitter']['thread'], 1):
                print(f"  {i}. {tweet}")
        print()

        print("💼 LINKEDIN POST")
        print("-" * 80)
        print(f"Headline: {result['content']['linkedin']['headline']}\n")
        print(result['content']['linkedin']['content'])
        print(f"\nHashtags: {' '.join(result['content']['linkedin']['hashtags'])}")
        print()

        print("📸 INSTAGRAM POST")
        print("-" * 80)
        print(result['content']['instagram']['caption'])
        print(f"\nHashtags: {' '.join(result['content']['instagram']['hashtags'])}")
        print(f"\nImage Prompt: {result['content']['instagram']['image_prompt']}")
        print()

        print("="*80)
        print("✅ Flow completed successfully! Ready to publish! ✅")
        print("="*80)

    except ValueError as e:
        print(f"\n❌ Configuration Error: {e}")
        print("\nTo run this example:")
        print("1. Get your Google API key from: https://makersuite.google.com/app/apikey")
        print("2. Set it as an environment variable: export GOOGLE_API_KEY='your-key'")
        print("3. Install dependencies: pip install google-generativeai water-ai")
    except Exception as e:
        print(f"\n❌ Flow execution failed: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    asyncio.run(main())
