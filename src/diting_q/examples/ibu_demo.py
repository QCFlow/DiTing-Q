"""Run with python -m diting_q.examples.ibu_demo (no provider required)."""
import numpy as np
from diting_q.rem import ibu

def main():
    a=np.array([[[.95,.1],[.05,.9]]]*2)
    counts={'00':4550,'01':450,'10':450,'11':4550}
    response=ibu.build_response(counts,a)
    result,details=ibu.combine_results(counts,response,return_details=True)
    assert min(result.values()) >= 0 and np.isclose(sum(result.values()),1)
    print(result)
    print('Converged:',details['converged'],'iterations:',details['iterations'])

if __name__=='__main__':main()
