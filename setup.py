from setuptools import setup, find_packages

setup(
    name="benchforge",
    version="0.1.0",
    description="Benchmark Construction and Contamination Detection Toolkit",
    author="A Vaibhav",
    packages=find_packages(exclude=["tests*", "examples*"]),
    python_requires=">=3.10",
    install_requires=[
        "numpy>=1.24.0",
        "openai>=1.0.0",
        "anthropic>=0.20.0",
    ],
    extras_require={
        "retrieval": [
            "sentence-transformers>=2.5.0",
            "faiss-cpu>=1.7.4",
        ],
        "export": ["datasets>=2.14.0"],
        "dev": ["pytest>=8.0", "pytest-cov"],
    },
)
