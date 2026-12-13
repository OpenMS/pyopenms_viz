# Documentation

## Building Docs Locally

1. Install pandoc (e.g. `sudo apt install pandoc` or `conda install -c conda-forge pandoc`).

2. From the repository root, install the pinned docs requirements and pyopenms_viz itself
	`pip install -r requirements.txt`
	`pip install .`

3. Build docs with sphinx-build
	`sphinx-build -b html ./ ./_build` ensure this is executed in the docs folder
