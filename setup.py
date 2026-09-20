# utils package for projects in services
# services package for testing
from setuptools import find_packages, setup

install_requires = [
    "apscheduler",
    "python-telegram-bot",
    "pandas>=2, <3",
    "dotenv",
    "pytz",
    # "SQLAlchemy>=2.0.23, <3",
    ## gen ai (OpenRouter, OpenAI-compatible over httpx)
    "httpx==0.27.2",
    "pillow",
    "tiktoken>=0, <1",  # might need later, token counter
    ## google-api (Google Sheets debt notes)
    "google-auth",
    "google-auth-oauthlib",
    "google-auth-httplib2",
    "google-api-python-client",
    "gspread",
    "oauth2client",
    ## file reader
    "python-multipart>=0, <1",  # file upload
    "instructor>=1, <2",  # also output guardrails
]

extras_require = {
    "dev": [
        # "mlflow",
        # "black>=18.6b4,<21",
        "pytest",
        "pytest-cov",
        "httpx",
        # "pytest-mock>=3.6.1",  # for access to mock fixtures in pytest
    ],
}

if __name__ == "__main__":
    setup(
        name="project-safi",
        version="0.1",
        description="webhook for telegram bot",
        author="Muhammad Nur Ichsan",
        packages=find_packages(),
        install_requires=install_requires,
        extras_require=extras_require,
    )
