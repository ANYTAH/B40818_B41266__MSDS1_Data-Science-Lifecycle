import nbformat as nbf, sys
from nbclient import NotebookClient
def build(cells, path, execute=True):
    nb = nbf.v4.new_notebook()
    nb.cells = [nbf.v4.new_markdown_cell(t) if k=='md' else nbf.v4.new_code_cell(t) for k,t in cells]
    nb.metadata['kernelspec']={'display_name':'Python 3','language':'python','name':'python3'}
    if execute:
        NotebookClient(nb, timeout=1800, kernel_name='python3', resources={'metadata':{'path':'.'}}).execute()
    nbf.write(nb, path)
