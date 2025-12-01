# Step 8: Create setup script
#%%writefile medassistai/setup.py


from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

with open("requirements.txt", "r", encoding="utf-8") as fh:
    requirements = fh.read().splitlines()

setup(
    name="medassist-ai",
    version="2.0.0",
    author="MedAssist AI Team",
    author_email="contact@medassist-ai.com",
    description="Multi-Agent Clinical Decision Support System",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/yourusername/medassist-ai",
    packages=find_packages(),
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Healthcare Industry",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Scientific/Engineering :: Medical Science Apps.",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
    ],
    python_requires=">=3.9",
    install_requires=requirements,
    entry_points={
        "console_scripts": [
            "medassist=main:main",
        ],
    },
    include_package_data=True,
    package_data={
        "medassistai": [
            "data/*.json",
            "config/*.yaml",
            "templates/*.html",
        ],
    },
)