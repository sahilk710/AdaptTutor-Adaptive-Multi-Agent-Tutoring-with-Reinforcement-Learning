from setuptools import setup, find_packages

setup(
    name="adapt-tutor",
    version="1.0.0",
    description="AdaptTutor: Adaptive Multi-Agent Tutoring System with Reinforcement Learning",
    author="Sahil Kasliwal",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    python_requires=">=3.10",
    install_requires=[
        "torch>=2.0.0",
        "numpy>=1.24.0",
        "gymnasium>=0.29.0",
        "stable-baselines3>=2.1.0",
        "pandas>=2.0.0",
        "pyyaml>=6.0",
        "scipy>=1.10.0",
        "matplotlib>=3.7.0",
        "seaborn>=0.12.0",
        "plotly>=5.15.0",
        "streamlit>=1.28.0",
        "tqdm>=4.65.0",
        "tensorboard>=2.14.0",
    ],
)
