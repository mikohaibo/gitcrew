import os
import requests
import subprocess
import json
from datetime import datetime
from pathlib import Path
from typing import Any, Union
import backoff
from pydantic import Field
from crewai import Agent, Task, Crew, Process
from crewai.tools import BaseTool
from langchain_openai import ChatOpenAI
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_community.llms import Ollama


import logging
logging.basicConfig(level=logging.DEBUG)
# export LOG_LEVEL=DEBUG
# export LANGCHAIN_VERBOSE=true

# Configuration
GITHUB_TOKEN = os.getenv('GITHUB_TOKEN')  # Optional: for higher rate limits
REPO_OWNER = os.getenv('REPO_OWNER')  # Change this to your target repo owner
REPO_NAME = os.getenv('REPO_NAME')      # Change this to your target repo name
LOCAL_REPO_PATH = os.getenv('LOCAL_REPO_PATH')  # Change this to your local repo path

def format_issues_for_analysis(issues):
    """Format issues data for the agent to analyze"""
    if not issues:
        return "No open issues found in the repository."
    
    formatted_issues = []
    for i, issue in enumerate(issues, 1):
        issue_text = f"""
Issue #{i}:
- Title: {issue['title']}
- Number: #{issue['number']}
- Created: {issue['created_at'][:10]}
- Author: {issue['user']['login']}
- Labels: {', '.join([label['name'] for label in issue['labels']]) if issue['labels'] else 'None'}
- Body Preview: {issue['body'][:500] if issue['body'] else 'No description'}...
- URL: {issue['html_url']}
"""
        formatted_issues.append(issue_text.strip())
    
    return "\n\n" + "\n\n".join(formatted_issues)

class GitHubIssuesFetcher:
    """Helper class to fetch GitHub issues"""
    
    def __init__(self, owner, repo, token=None):
        self.owner = owner
        self.repo = repo
        self.token = token
        self.base_url = f"https://api.github.com/repos/{owner}/{repo}"
        
    def get_open_issues(self, limit=10):
        """Fetch open issues from the repository"""
        url = f"{self.base_url}/issues"
        headers = {}
        
        if self.token:
            headers['Authorization'] = f'token {self.token}'
            
        params = {
            'state': 'open',
            'sort': 'created',
            'direction': 'desc',
            'per_page': limit
        }
        
        try:
            response = requests.get(url, headers=headers, params=params)
            response.raise_for_status()
            
            issues = response.json()
            # Filter out pull requests (GitHub API includes PRs in issues)
            issues = [issue for issue in issues if 'pull_request' not in issue]
            
            return issues[:limit]  # Ensure we don't exceed the limit
            
        except requests.exceptions.RequestException as e:
            print(f"Error fetching issues: {e}")
            return []

class GitRepositoryManager:
    """Helper class to manage local git repository operations"""
    
    def __init__(self, repo_path):
        self.repo_path = Path(repo_path)
        if not self.repo_path.exists():
            raise ValueError(f"Repository path does not exist: {repo_path}")
    
    def run_git_command(self, command):
        """Execute a git command in the repository directory"""
        try:
            result = subprocess.run(
                command,
                cwd=self.repo_path,
                shell=True,
                capture_output=True,
                text=True,
                check=True
            )
            return result.stdout.strip()
        except subprocess.CalledProcessError as e:
            print(f"Git command failed: {e}")
            print(f"Error output: {e.stderr}")
            return None
    
    def create_branch(self, branch_name):
        """Create and checkout a new branch"""
        # Ensure we're on main/master first
        self.run_git_command("git checkout main 2>/dev/null || git checkout master")
        self.run_git_command("git pull")
        
        # Create and checkout new branch
        result = self.run_git_command(f"git checkout -b {branch_name}")
        return result is not None
    
    def get_current_branch(self):
        """Get the current branch name"""
        return self.run_git_command("git branch --show-current")
    
    def commit_changes(self, message):
        """Stage and commit all changes"""
        self.run_git_command("git add .")
        return self.run_git_command(f'git commit -m "{message}"')
    
    def get_file_content(self, file_path):
        """Read content of a file in the repository"""
        full_path = self.repo_path / file_path
        if full_path.exists():
            return full_path.read_text()
        return None
    
    def write_file_content(self, file_path, content):
        """Write content to a file in the repository"""
        full_path = self.repo_path / file_path
        full_path.parent.mkdir(parents=True, exist_ok=True)
        full_path.write_text(content)
    
    def find_files_by_extension(self, extensions, exclude_dirs=None):
        """Find files with specific extensions"""
        if exclude_dirs is None:
            exclude_dirs = {'.git', 'node_modules', '__pycache__', '.venv', 'venv'}
        
        files = []
        for ext in extensions:
            for file_path in self.repo_path.rglob(f"*.{ext}"):
                if not any(part in exclude_dirs for part in file_path.parts):
                    files.append(file_path.relative_to(self.repo_path))
        return files

class GitBranchTool(BaseTool):
    name: str = "Create Git Branch"
    description: str = "Creates a new git branch and switches to it. Input should be branch name."
    repo_manager: GitRepositoryManager = Field(exclude=True)

    def __init__(self, repo_manager):
        super().__init__(repo_manager=repo_manager)
        # self.repo_manager = repo_manager
    
    def _run(self, branch_name: str) -> str:
        try:
            if self.repo_manager.create_branch(branch_name):
                current = self.repo_manager.get_current_branch()
                return f"Successfully created and switched to branch: {current}"
            else:
                return f"Failed to create branch: {branch_name}"
        except Exception as e:
            return f"Error creating branch: {str(e)}"

class ReadFileTool(BaseTool):
    name: str = "Read File"
    description: str = "Read the content of a file in the repository. Input should be the file path."
    repo_manager: GitRepositoryManager = Field(exclude=True)

    def __init__(self, repo_manager):
        super().__init__(repo_manager=repo_manager)
        # self.repo_manager = repo_manager
    
    def _run(self, file_path: str) -> str:
        try:
            content = self.repo_manager.get_file_content(file_path)
            if content is not None:
                return f"Content of {file_path}:\n{content}"
            else:
                return f"File not found: {file_path}"
        except Exception as e:
            return f"Error reading file: {str(e)}"

class WriteFileTool(BaseTool):
    name: str = "Write File"
    description: str = "Write content to a file in the repository. Input should be 'filepath|||content' (separated by three pipes)."
    repo_manager: GitRepositoryManager = Field(exclude=True)

    def __init__(self, repo_manager):
        super().__init__(repo_manager=repo_manager)
        # self.repo_manager = repo_manager
    
    def _run(self, input_str: str) -> str:
        if isinstance(input_str, dict):
            input_str = input_str.get("input_str") or next(iter(input_str.values()))
        else:
            input_str = input_str
        try:
            if '|||' not in input_str:
                return "Error: Input must be in format 'filepath|||content'"
            
            file_path, content = input_str.split('|||', 1)
            self.repo_manager.write_file_content(file_path.strip(), content.strip())
            return f"Successfully wrote content to {file_path}"
        except Exception as e:
            return f"Error writing file: {str(e)}"

class GitCommitTool(BaseTool):
    name: str = "Git Commit"
    description: str = "Stage and commit all changes with a commit message. Input should be the commit message."
    repo_manager: GitRepositoryManager = Field(exclude=True)

    def __init__(self, repo_manager):
        super().__init__(repo_manager=repo_manager)
        # self.repo_manager = repo_manager
    
    def _run(self, commit_message: str) -> str:
        try:
            result = self.repo_manager.commit_changes(commit_message)
            if result:
                return f"Successfully committed changes: {commit_message}"
            else:
                return "No changes to commit or commit failed"
        except Exception as e:
            return f"Error committing changes: {str(e)}"

class ListFilesTool(BaseTool):
    name: str = "List Repository Files"
    description: str = "List files in the repository by extension. Input should be file extensions separated by commas (e.g., 'py,js,md')."
    repo_manager: GitRepositoryManager = Field(exclude=True)

    def __init__(self, repo_manager):
        super().__init__(repo_manager=repo_manager)
        # self.repo_manager = repo_manager
    
    def _run(self, extensions_str: str) -> str:
        try:
            extensions = [ext.strip() for ext in extensions_str.split(',')]
            files = self.repo_manager.find_files_by_extension(extensions)
            if files:
                file_list = '\n'.join([str(f) for f in files[:20]])  # Limit to 20 files
                return f"Found {len(files)} files (showing first 20):\n{file_list}"
            else:
                return "No files found with the specified extensions"
        except Exception as e:
            return f"Error listing files: {str(e)}"


def create_github_issues_crew(repo_owner, repo_name, local_repo_path):
    """Create and configure the CrewAI crew"""
    
    # # Initialize the LLM
    llm = ChatOpenAI(
        model="gpt-4o-mini",
        temperature=0.1
    )
    # llm = ChatGoogleGenerativeAI(
    #     model="gemini-2.5-flash-latest",
    #     temperature=0.1
    # )

    # Initialize Ollama LLM for the code implementer
    ollama_llm = Ollama(
        model="llama3",  # Change to your preferred Ollama model name
        base_url="http://localhost:11434",  # Default Ollama endpoint
        temperature=0.1
    )


    # Initialize repository manager
    repo_manager = GitRepositoryManager(local_repo_path)
    # Instantiate tools
    branch_tool = GitBranchTool(repo_manager)
    read_file_tool = ReadFileTool(repo_manager)
    write_file_tool = WriteFileTool(repo_manager)
    commit_tool = GitCommitTool(repo_manager)
    list_files_tool = ListFilesTool(repo_manager)

    
    # Create the GitHub Issues Analyzer Agent
    github_analyzer = Agent(
        role='GitHub Issues Analyst',
        goal=f'Analyze and summarize open issues from the {repo_owner}/{repo_name} repository',
        backstory="""You are an experienced software analyst who specializes in 
        examining GitHub repositories and understanding project health through issue analysis. 
        You have a keen eye for identifying patterns, categorizing problems, and providing 
        actionable insights from issue data. You focus on finding issues that can be 
        realistically addressed through code changes.""",
        verbose=True,
        allow_delegation=False,
        max_rpm=3,
        llm=llm
    )
    
    # Create the Code Implementation Agent
    code_implementer = Agent(
        role='Senior Software Developer',
        goal='Implement code changes to address GitHub issues based on analysis recommendations using the available repository tools.',
        backstory="""You are a senior software developer with extensive experience in 
        multiple programming languages and frameworks. You excel at understanding issue 
        requirements and implementing clean, maintainable solutions. You always create 
        proper git branches for your work and write clear commit messages. You focus on 
        simple, targeted fixes that directly address the reported issues.

        IMPORTANT: Use the provided tools (for git branch creation, file reading/writing, committing, and listing files) to make all repository changes. Do not just describe what you would do—actually use the tools to perform the actions.
        """,
        verbose=True,
        allow_delegation=False,
        llm=ollama_llm,
        max_rpm=2,
        tools=[branch_tool, read_file_tool, write_file_tool, commit_tool, list_files_tool]
    )
    
    # Fetch the actual issues data
    fetcher = GitHubIssuesFetcher(repo_owner, repo_name, GITHUB_TOKEN)
    issues = fetcher.get_open_issues(limit=5)  # Reduced for more focused analysis
    issues_data = format_issues_for_analysis(issues)
    
    # Get repository structure for context
    common_extensions = ['py', 'js', 'ts', 'java', 'cpp', 'c', 'h', 'md', 'json', 'yaml', 'yml']
    repo_files = repo_manager.find_files_by_extension(common_extensions)
    repo_structure = "\n".join([str(f) for f in repo_files[:50]])  # Limit to first 50 files
    
    # Create the analysis task
    analyze_issues_task = Task(
        description=f"""
        Analyze the following open issues from the {repo_owner}/{repo_name} GitHub repository:
        
        {issues_data}
        
        Repository structure (sample files):
        {repo_structure}
        
        Provide a comprehensive analysis that includes:
        1. Total number of issues analyzed
        2. Issues that can be addressed through code changes (categorize by type: bug fixes, feature additions, documentation updates, etc.)
        3. Specific, actionable recommendations for each addressable issue
        4. Priority ranking of issues based on impact and implementation difficulty
        5. For each recommended fix, specify:
           - Which files likely need to be modified
           - What type of changes are needed (fix, enhancement, documentation)
           - Estimated complexity (simple/medium/complex)
        
        Focus on issues that have clear, implementable solutions rather than vague feature requests.
        """,
        agent=github_analyzer,
        expected_output="""A structured analysis report containing:
        - Executive summary
        - List of implementable issues with specific recommendations
        - File modification suggestions
        - Priority ranking with implementation complexity"""
    )
    
    # Create the implementation task
    implement_fixes_task = Task(
        description=f"""
        Based on the analysis recommendations, implement code changes to address the most 
        critical and feasible issues. For each issue you decide to work on:
        
        1. Create a new git branch with a descriptive name (e.g., 'fix-issue-123-memory-leak')
        2. Examine the relevant files in the local repository at: {local_repo_path}
        3. Implement the necessary changes
        4. Commit the changes with a clear commit message
        
        Repository path: {local_repo_path}
        
        Focus on:
        - Simple bug fixes that don't require major architectural changes
        - Documentation improvements
        - Code quality improvements (typos, formatting, etc.)
        - Small feature additions that are clearly specified
        
        For each implementation:
        - Explain what issue you're addressing
        - Show the changes you made
        - Explain why this solution addresses the issue
        
        IMPORTANT: Only work on issues where you can make confident, safe changes.
        Avoid complex changes that might introduce new bugs.
        """,
        agent=code_implementer,
        expected_output="""A detailed report of implemented changes including:
        - List of branches created
        - Description of issues addressed
        - Specific code changes made
        - Commit messages used
        - Explanation of how each change addresses the original issue""",
        context=[analyze_issues_task],
        max_retries=3
    )
    
    # Add custom tools for the code implementer
    def create_branch_and_implement(issue_description, branch_name, file_changes):
        """Custom function to handle git operations and file changes"""
        try:
            # Create branch
            print(f"Creating branch: {branch_name}")
            if repo_manager.create_branch(branch_name):
                print(f"Successfully created and checked out branch: {branch_name}")
                
                # Apply changes
                changes_made = []
                for file_path, new_content in file_changes.items():
                    try:
                        repo_manager.write_file_content(file_path, new_content)
                        changes_made.append(file_path)
                        print(f"Modified file: {file_path}")
                    except Exception as e:
                        print(f"Error modifying {file_path}: {e}")
                
                # Commit changes
                if changes_made:
                    commit_message = f"Fix: {issue_description}\n\nFiles modified: {', '.join(changes_made)}"
                    repo_manager.commit_changes(commit_message)
                    print(f"Committed changes: {commit_message}")
                    return True
                    
            return False
        except Exception as e:
            print(f"Error in branch creation/implementation: {e}")
            return False
    
    # Make repository manager available to agents (simplified approach)
    # In a more advanced setup, you'd create custom tools
    globals()['repo_manager'] = repo_manager
    globals()['create_branch_and_implement'] = create_branch_and_implement
    
    # Create and configure the crew
    crew = Crew(
        agents=[github_analyzer, code_implementer],
        tasks=[analyze_issues_task, implement_fixes_task],
        verbose=True,
        process=Process.sequential
    )
    
    return crew

@backoff.on_exception(
    backoff.expo,
    Exception,  # You can specify a more precise exception, e.g., openai.error.RateLimitError
    max_tries=5,
    jitter=None
)
def run_crew_with_backoff(crew):
    return crew.kickoff()

def main():
    """Main function to run the GitHub issues analysis and implementation"""
    print(f"Starting GitHub Issues Analysis and Implementation for {REPO_OWNER}/{REPO_NAME}")
    print(f"Local repository: {LOCAL_REPO_PATH}")
    print("=" * 80)
    
    # Validate local repository path
    if not os.path.exists(LOCAL_REPO_PATH):
        print(f"Error: Local repository path does not exist: {LOCAL_REPO_PATH}")
        print("Please update LOCAL_REPO_PATH to point to your cloned repository")
        return
    
    # Create the crew
    try:
        crew = create_github_issues_crew(REPO_OWNER, REPO_NAME, LOCAL_REPO_PATH)
        

        # Execute the analysis and implementation
        try:
            result = run_crew_with_backoff(crew)
            print("\n" + "=" * 80)
            print("ANALYSIS AND IMPLEMENTATION COMPLETE")
            print("=" * 80)
            print(result)
            print(result)
        except Exception as e:
            import traceback
            print("Exception occurred during crew.kickoff():")
            traceback.print_exc()
        
        # Show current git status
        repo_manager = GitRepositoryManager(LOCAL_REPO_PATH)
        current_branch = repo_manager.get_current_branch()
        print(f"\nCurrently on branch: {current_branch}")
        print("\nTo see all branches created, run: git branch")
        print("To see changes made, run: git log --oneline")
        
    except Exception as e:
        print(f"Error during analysis/implementation: {e}")
        print("Make sure you have:")
        print("1. Set up your OPENAI_API_KEY environment variable")
        print("2. Updated LOCAL_REPO_PATH to point to your cloned repository")

if __name__ == "__main__":
    # Set up your OpenAI API key
    if not os.getenv('OPENAI_API_KEY'):
        print("Please set your OPENAI_API_KEY environment variable")
        print("Example: export OPENAI_API_KEY='your-api-key-here'")
        exit(1)
    
    # Validate local repository path
    if LOCAL_REPO_PATH == "/path/to/your/local/repo":
        print("Please update LOCAL_REPO_PATH in the script to point to your local repository")
        exit(1)
    
    main()