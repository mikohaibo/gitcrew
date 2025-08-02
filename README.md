# Greenidge Airflow CrewAI Automation

This repository provides an automated workflow for analyzing and addressing GitHub issues in a codebase using [CrewAI](https://github.com/joaomdmoura/crewai), large language models (LLMs), and local Git operations. The system fetches open issues from a GitHub repository, analyzes them, and implements code changes in your local repository using AI agents.

---

## Features

- **Automated GitHub Issue Analysis:** Uses LLMs to analyze open issues and recommend actionable solutions.
- **Automated Code Implementation:** Applies code changes, creates branches, and commits fixes using AI agents.
- **Local Git Integration:** All changes are made directly in your local repository using standard Git commands.
- **Flexible LLM Backend:** Supports both OpenAI and locally hosted Ollama models.

---

## Getting Started

### 1. Clone the Repository

```bash
git clone https://github.com/yourusername/greenidge-airflow.git
cd greenidge-airflow
```

### 2. Set Up a Python Virtual Environment

It is recommended to use a virtual environment to manage dependencies:

```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies

Install all required Python packages using `requirements.txt`:

```bash
pip install -r requirements.txt
```

### 4. Configure Environment Variables

Create a `.env` file in the root directory of the project and add the following variables:

```env
# .env

# GitHub personal access token (optional, for higher rate limits)
GITHUB_TOKEN=your_github_token_here

# GitHub repository owner and name
REPO_OWNER=your_github_username_or_org
REPO_NAME=your_repository_name

# Path to your local clone of the repository
LOCAL_REPO_PATH=/absolute/path/to/your/local/repo

# OpenAI API key (required if using OpenAI LLM)
OPENAI_API_KEY=your_openai_api_key_here

# Ollama model and endpoint (if using Ollama)
OLLAMA_MODEL=llama3
OLLAMA_BASE_URL=http://localhost:11434
```

**Note:**  
- Replace the values with your actual credentials and paths.
- If you are using a local LLM with Ollama, ensure the model is downloaded and the server is running.

### 5. Activate the Environment Variables

You can use [python-dotenv](https://pypi.org/project/python-dotenv/) or export variables manually:

```bash
export $(grep -v '^#' .env | xargs)
```

Or, if using an IDE like VS Code, it may load `.env` automatically.

---

## Usage

Run the main script to start the analysis and implementation workflow:

```bash
python main.py
```

The script will:
- Fetch open issues from your GitHub repository.
- Analyze and recommend fixes.
- Apply code changes in your local repository using AI agents.

---

## Notes

- Ensure your local repository path is correct and points to a valid Git repository.
- The script will create new branches and commit changes automatically.
- For best results, use a test repository or a feature branch.

---

## Troubleshooting

- If you encounter errors about missing environment variables, double-check your `.env` file.
- Make sure your virtual environment is activated before running the script.
- If using Ollama, ensure the server is running and the model is available.

---

## License

This project is licensed under the MIT License.

