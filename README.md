# LinkedIn Content Manager v2

An autonomous LinkedIn content creation pipeline powered by Groq AI. This tool creates a complete workflow for generating, optimizing, and scheduling high-quality LinkedIn posts through a sequential agent pipeline.

## Features

- **Research Agent**: Analyzes current LinkedIn trends and provides insights for your topic
- **Content Writer**: Generates compelling LinkedIn posts with strong hooks and clear CTAs
- **Content Critic**: Provides detailed feedback and scoring on post quality
- **Post Optimizer**: Refines content based on critique for maximum engagement
- **Publishing Strategist**: Creates complete publishing briefs with timing, hashtags, and engagement strategies
- **Fallback Model Support**: Automatically switches to backup models if quota limits are reached

## Requirements

- Python 3.8+
- Groq API key (or OpenAI API key as fallback)
- Required Python packages (see requirements.txt)

## Installation

1. Clone or download this repository
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

3. Set up your environment variables by creating a `.env` file in the project root:
   ```
   GROQ_API_KEY=your_groq_api_key_here
   GROQ_MODEL_NAME=llama-3.1-8b-instant  # Optional, defaults to llama-3.1-8b-instant
   GROQ_FALLBACK_MODEL_NAME=llama-3.1-8b-instant  # Optional, for quota fallback
   ```

   Alternatively, you can use OpenAI API keys:
   ```
   OPENAI_API_KEY=your_openai_api_key_here
   OPENAI_MODEL_NAME=gpt-3.5-turbo  # Optional
   OPENAI_FALLBACK_MODEL_NAME=gpt-4  # Optional
   ```

## Usage

### Command Line

Run the script with a topic:
```bash
python linkedin_content_manager_v2.py --topic "AI in Healthcare"
```

Or run interactively:
```bash
python linkedin_content_manager_v2.py
```
You'll be prompted to enter a topic if not provided via command line.

### Output

The tool will generate:
1. **Research Brief**: Trending angles, hashtags, and hook ideas
2. **Post Draft**: Initial content draft
3. **Content Critique**: Detailed scoring and feedback
4. **Optimized Post**: Refined, publish-ready content
5. **Publishing Brief**: Complete strategy including timing, hashtags, and engagement tips

## Dependencies

- `langchain-core`: For prompt templating
- `groq`: Official Groq Python client
- `python-dotenv`: Environment variable management
- `pydantic`: Data validation (used by langchain)

## Configuration

The tool supports flexible configuration through environment variables:

- **GROQ_API_KEY**: Your Groq API key (required)
- **GROQ_MODEL_NAME**: Primary model to use (default: llama-3.1-8b-instant)
- **GROQ_FALLBACK_MODEL_NAME**: Backup model for quota issues (default: llama-3.1-8b-instant)

OpenAI compatibility:
- **OPENAI_API_KEY**: Alternative to GROQ_API_KEY
- **OPENAI_MODEL_NAME**: Alternative primary model
- **OPENAI_FALLBACK_MODEL_NAME**: Alternative fallback model

## Error Handling

The tool includes robust error handling for:
- Missing API keys
- Quota/rate limit issues (with automatic fallback)
- Network connectivity problems
- Invalid responses from AI models

## Contributing

Feel free to submit issues, feature requests, or pull requests to improve the LinkedIn Content Manager.

## License

This project is open source. Please check the license file for details.