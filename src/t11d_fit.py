"""N1 fitting implementation copied verbatim from approved T10A HF2; no older imports."""
import numpy as np
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.exceptions import ConvergenceWarning
import warnings
class FitFailed(RuntimeError): pass

def fit(s,y,audit=None):
    """N1 reusable fit: training-only scaling; gradient in standardized coordinates."""
    s=np.asarray(s,dtype=float);y=np.asarray(y,dtype=float)
    mu=float(s.mean());sd=float(s.std(ddof=0));n=len(y)
    def fail(reason):
        if audit is not None: audit['failed_fits']+=1
        raise FitFailed(reason)
    if not np.isfinite(s).all() or not np.isfinite(sd) or sd<=0 or len(np.unique(y))!=2: fail('INVALID_TRAINING_INPUT')
    z=(s-mu)/sd; X=np.column_stack((np.ones(n),z))
    def grad(t):return X.T@(expit(X@t)-y)/n
    def valid(t):return np.isfinite(t).all() and np.max(np.abs(grad(t)))<1e-8
    def objective(t):
        u=X@t;return float(np.mean(np.logaddexp(0,u)-y*u))
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always',ConvergenceWarning);warnings.simplefilter('ignore',FutureWarning)
        try:m=LogisticRegression(penalty=None,solver='lbfgs',max_iter=1000,tol=1e-10).fit(z[:,None],y)
        except (ValueError,FloatingPointError,OverflowError) as exc:fail('LBFGS_NO_SOLUTION_'+type(exc).__name__)
    t=np.array([m.intercept_[0],m.coef_[0,0]],dtype=float)
    if not any(issubclass(v.category,ConvergenceWarning) for v in w) and valid(t):
        solver='lbfgs_fits'
    else:
        solver='irls_fits'
        for _ in range(100):
            if valid(t):break
            if not np.isfinite(t).all():fail('IRLS_NONFINITE_START')
            prob=expit(X@t);weight=prob*(1-prob);H=(X.T*weight)@X/n;g=grad(t)
            try:step=np.linalg.solve(H,g)
            except np.linalg.LinAlgError:fail('IRLS_SINGULAR_HESSIAN')
            old=objective(t);scale=1.
            for _ in range(60):
                candidate=t-scale*step
                if np.isfinite(candidate).all() and (objective(candidate)<=old+1e-15 or valid(candidate)):break
                scale*=.5
            else:fail('IRLS_LINE_SEARCH')
            t=candidate
        if not valid(t):fail('IRLS_GRADIENT_NOT_MET')
    if audit is not None:audit[solver]+=1
    b=float(t[1]/sd);a=float(t[0]-t[1]*mu/sd)
    if not np.isfinite([a,b]).all():fail('BACKTRANSFORM_NONFINITE')
    return a,b
