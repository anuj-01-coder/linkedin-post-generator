"""
Autonomous LinkedIn Content Manager using Groq
Creates a sequential pipeline of agents for LinkedIn content generation.
"""

import argparse
import os
import sys
from typing import Optional

from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
import groq


def get_env_variable(key: str) -> Optional[str]:
    value = os.getenv(key)
    if value is None:
        return None
    value = value.strip()
    return value if value else None


def load_configuration() -> dict:
    """Load required API keys from environment variables."""
    load_dotenv(override=True)

    config = {
        "groq_api_key": get_env_variable("GROQ_API_KEY") or get_env_variable("OPENAI_API_KEY"),
        "groq_model_name": get_env_variable("GROQ_MODEL_NAME") or get_env_variable("OPENAI_MODEL_NAME") or "llama-3.1-8b-instant",
        "groq_fallback_model_name": get_env_variable("GROQ_FALLBACK_MODEL_NAME") or get_env_variable("OPENAI_FALLBACK_MODEL_NAME") or "llama-3.1-8b-instant",
    }

    missing = [key for key, value in config.items() if value is None and key == "groq_api_key"]
    if missing:
        raise EnvironmentError(
            "Missing required environment variables: " + ", ".join(missing)
        )

    return config


def print_section(title: str, content: str) -> None:
    """Print a formatted section with title and content."""
    separator = "=" * max(len(title), 60)
    print(f"\n{separator}\n{title}\n{separator}\n{content}\n")


def create_groq_client(api_key: str) -> groq.Groq:
    return groq.Groq(api_key=api_key)


def is_quota_error(exc: Exception) -> bool:
    error_code = getattr(exc, "status_code", None) or getattr(exc, "http_status", None)
    if error_code == 429:
        return True

    error_code_name = getattr(exc, "code", None)
    if isinstance(error_code_name, str) and any(term in error_code_name.lower() for term in ["quota", "insufficient", "exceeded"]):
        return True

    error_message = str(exc).lower()
    if any(term in error_message for term in ["quota", "insufficient", "exceeded"]):
        return True

    return False


def invoke_groq_completion(client: groq.Groq, prompt_text: str, model_name: str) -> str:
    response = client.chat.completions.create(
        model=model_name,
        messages=[{"role": "user", "content": prompt_text}],
        temperature=0.7,
    )

    if not response.choices or len(response.choices) == 0:
        raise RuntimeError("Groq returned no completion choices.")

    return response.choices[0].message.content


def invoke_prompt_with_fallback(
    prompt: PromptTemplate,
    client: groq.Groq,
    api_key: str,
    model_name: str,
    fallback_model_name: str,
    **inputs,
) -> str:
    prompt_text = prompt.format(**inputs)
    try:
        return invoke_groq_completion(client, prompt_text, model_name)
    except Exception as exc:
        if fallback_model_name and fallback_model_name != model_name and is_quota_error(exc):
            print(
                f"Primary model '{model_name}' quota exceeded. Switching to fallback model '{fallback_model_name}'...",
                file=sys.stderr,
            )
            fallback_client = create_groq_client(api_key)
            return invoke_groq_completion(fallback_client, prompt_text, fallback_model_name)

        raise


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Autonomous LinkedIn Content Manager using Groq."
    )
    parser.add_argument(
        "--topic",
        "-t",
        help="LinkedIn topic or niche (e.g., 'AI in Healthcare')",
        type=str,
        required=False,
    )

    args = parser.parse_args()
    topic = args.topic or input("Enter a LinkedIn topic or niche: ").strip()
    
    if not topic:
        print("Error: Topic is required.", file=sys.stderr)
        return 1

    try:
        config = load_configuration()
        client = create_groq_client(config["groq_api_key"])

        print_section(
            "LinkedIn Content Manager",
            f"Generating content pipeline for topic: '{topic}'"
        )

        # Step 1: Research Trends
        print("Step 1: Researching LinkedIn trends...")
        research_prompt = PromptTemplate(
            input_variables=["topic"],
            template="""You are a LinkedIn trend researcher. Research and provide insights on:
Topic: {topic}

Provide 3-5 trending angles, relevant hashtags, and content hook ideas that are currently performing well on LinkedIn.

Format your response as:
- Trending Angles: (list the angles)
- Key Hashtags: (list hashtags)
- Hook Ideas: (list hook starters)
- Engagement Tips: (key tips for this topic)"""
        )
        research_output = invoke_prompt_with_fallback(
            research_prompt,
            client,
            config["groq_api_key"],
            config["groq_model_name"],
            config["groq_fallback_model_name"],
            topic=topic,
        )
        print_section("Research Brief", research_output)

        # Step 2: Write Content
        print("Step 2: Writing LinkedIn post...")
        writer_prompt = PromptTemplate(
            input_variables=["topic", "research"],
            template="""You are a LinkedIn ghostwriter for industry leaders.

Topic: {topic}

Research brief:
{research}

Write a compelling LinkedIn post using the research insights. The post should:
- Have a strong hook in the first 2 lines that makes people click "see more"
- Include storytelling or value-driven body content
- Have a clear call-to-action
- Be 150-300 words
- Use a conversational, professional tone

Write the complete LinkedIn post now:"""
        )
        post_draft = invoke_prompt_with_fallback(
            writer_prompt,
            client,
            config["groq_api_key"],
            config["groq_model_name"],
            config["groq_fallback_model_name"],
            topic=topic,
            research=research_output,
        )
        print_section("Post Draft", post_draft)

        # Step 3: Critique
        print("Step 3: Critiquing the post...")
        critic_prompt = PromptTemplate(
            input_variables=["post"],
            template="""You are a harsh but fair content editor who has reviewed thousands of LinkedIn posts.

Review this LinkedIn post and provide detailed, honest feedback:

POST:
{post}

Evaluate and score (out of 10) these aspects:
1. Hook Strength: Will people click "see more"?
2. Storytelling Quality: Is it engaging?
3. Value Proposition: Is the value clear?
4. CTA Effectiveness: Is the call-to-action clear and compelling?
5. Tone: Is it professional yet conversational?
6. Formatting: Is it optimized for LinkedIn/mobile?
7. Viral Potential: Overall engagement potential

Format your response as:
SCORES:
- Hook Strength: X/10
- Storytelling: X/10
- Value: X/10
- CTA: X/10
- Tone: X/10
- Formatting: X/10
- Viral Potential: X/10

STRENGTHS:
(List 3-4 strengths)

WEAKNESSES:
(List 3-4 areas for improvement)

SPECIFIC IMPROVEMENT SUGGESTIONS:
(Provide actionable suggestions)"""
        )
        critique = invoke_prompt_with_fallback(
            critic_prompt,
            client,
            config["groq_api_key"],
            config["groq_model_name"],
            config["groq_fallback_model_name"],
            post=post_draft,
        )
        print_section("Content Critique", critique)

        # Step 4: Optimize
        print("Step 4: Optimizing the post...")
        optimizer_prompt = PromptTemplate(
            input_variables=["post", "critique"],
            template="""You are a LinkedIn growth expert and copywriter.

Original post:
{post}

Critic's feedback:
{critique}

Rewrite the post incorporating the critic's feedback. Focus on:
- Strengthening the hook
- Tightening the copy
- Optimizing formatting (short lines, strategic line breaks, emojis where appropriate)
- Strengthening the CTA
- Ensuring hashtag optimization

Produce a final, publish-ready LinkedIn post:"""
        )
        optimized_post = invoke_prompt_with_fallback(
            optimizer_prompt,
            client,
            config["groq_api_key"],
            config["groq_model_name"],
            config["groq_fallback_model_name"],
            post=post_draft,
            critique=critique,
        )
        print_section("Optimized Post", optimized_post)

        # Step 5: Schedule & Finalize
        print("Step 5: Preparing publishing brief...")
        scheduler_prompt = PromptTemplate(
            input_variables=["topic", "post"],
            template="""You are a LinkedIn publishing strategist.

Topic: {topic}

Final optimized post:
{post}

Create a complete publishing brief with:

1. RECOMMENDED POSTING TIME:
   - Best day(s): (suggest days)
   - Best time(s): (suggest times with timezone)
   - Reasoning: (why these times)

2. HASHTAG STRATEGY:
   - Primary hashtags: (5-7 relevant hashtags)
   - Secondary hashtags: (5-7 reach hashtags)
   - Optimal hashtag placement: (where to put them)

3. FIRST HOUR ENGAGEMENT STRATEGY:
   - Key actions to take in first hour
   - Comment engagement tips
   - Network activation strategy

4. FINAL FORMATTED POST:
   (Present the post with optimal formatting and hashtags for copy-paste)"""
        )
        publishing_brief = invoke_prompt_with_fallback(
            scheduler_prompt,
            client,
            config["groq_api_key"],
            config["groq_model_name"],
            config["groq_fallback_model_name"],
            topic=topic,
            post=optimized_post,
        )
        print_section("Publishing Brief & Strategy", publishing_brief)

        # Final summary
        print_section(
            "SUCCESS - Content Ready to Publish",
            "Your LinkedIn post has been researched, written, critiqued, optimized, and scheduled.\n\n"
            "Next steps:\n"
            "1. Review the final formatted post above\n"
            "2. Follow the recommended posting time\n"
            "3. Use the hashtag strategy provided\n"
            "4. Execute the first-hour engagement strategy\n"
            "5. Monitor performance and engagement"
        )

        return 0

    except Exception as exc:
        print("An error occurred while generating LinkedIn content:", file=sys.stderr)

        error_code = getattr(exc, "http_status", None) or getattr(exc, "status_code", None)
        error_type = getattr(exc, "code", None) or getattr(exc, "error", None)

        if error_code == 429 or (isinstance(error_type, str) and "quota" in error_type.lower()):
            print(
                "Error: Groq quota or rate limit issue detected. Please check your Groq plan/billing details and quota usage, "
                "or switch to a model with available quota.",
                file=sys.stderr,
            )

        print(str(exc), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
