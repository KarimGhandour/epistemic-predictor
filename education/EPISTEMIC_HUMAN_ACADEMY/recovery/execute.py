exec(open('/tmp/course.py').read())
from nbclient import NotebookClient
from time import perf_counter
start=perf_counter()
os.environ['JUPYTER_RUNTIME_DIR']='/tmp/akernel'
os.environ['IPYTHONDIR']='/tmp/akernel/ipython'
os.environ['JUPYTER_PATH']=str(Path.cwd()/'.venv/share/jupyter')
os.environ['ACADEMY_LJER']='/workspace/scratch/ratings.csv'
client=NotebookClient(book,timeout=240,kernel_name="python3",record_timing=True,store_widget_state=False)
client.execute()
print('ok',len(cells),perf_counter()-start)
nb.write(book,'/tmp/master.ipynb')
