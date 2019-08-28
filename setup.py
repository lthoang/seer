
from setuptools import setup, find_packages


try:
    import numpy as np
except ImportError:
    exit('Please install numpy>=1.14 first.')

with open('README.md', 'r') as fh:
    long_description = fh.read()

setup(
    name='seer',
    version='0.1',
    description='Synthesizing Explanation for Explainable Recommendation',
    long_description=long_description,
    long_description_content_type='text/markdown',
    author='Trung-Hoang Le, Hady W. Lauw',
    author_email='lthoang@apcs.vn',
    url='https://seer.preferred.ai',
    install_requires=[
        'numpy',
        'tqdm>=4.19',
        'pandas==0.22.0',
        'chainer==4.5.0',
        'torch==0.4.1',
        'torchtext==0.1.1',
        'config==0.4.2',
    ],
    packages=find_packages(),
)
