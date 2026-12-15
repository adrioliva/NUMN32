import numpy as np
import scipy as sp
import scipy.linalg
import matplotlib.pyplot as plt
from types import FunctionType




class IVP:
    """
    Class representing an Initial Value Problem (IVP) 
    for an Ordinary Differential Equation (ODE) system.

    ------
    INPUTS
    ------
    t0 : float
        The initial time.
    y0 : np.ndarray
        The initial state vector.
    T : float
        The final time for the simulation.
    A/g : np.ndarray or FunctionType
        The matrix A for the linear ODE system 
        or a function g(t, y) for a generic ODE system.
    """
    def __init__(self, t0: float, y0: np.ndarray, T: float):
        self.t0 = t0
        self.y0 = y0
        self.T = T

    def f(self, t: float, y: np.ndarray) -> np.ndarray:
        """
        Function that defines the ODE system.
        """
        raise NotImplementedError("The function f must be implemented in the inherited class.")




class LTE(IVP):
    def __init__ (self, t0: float, y0: np.ndarray, T: float, A: np.ndarray):
        super ().__init__(t0 = t0, T = T, y0 = y0)
        self.A = A

    def f(self, t: float, y: np.ndarray) -> np.ndarray:
        """
        Computes the test linear ODE system function.
        """
        return self.A @ y

    def exact(self, t: float) -> np.ndarray:
        """
        Computes the exact solution of the test linear ODE system.
        """
        return sp.linalg.expm(self.A * (t - self.t0)) @ self.y0




class Generic(IVP):
    def __init__ (self, t0: float, y0: np.ndarray, T: float, g: FunctionType):
        super ().__init__(t0 = t0, T = T, y0 = y0)
        self.g = g

    def f(self, t: float, y: np.ndarray) -> np.ndarray:
        """
        Computes the ODE system function.
        """
        return self.g(t, y)




class LoktaVolterra(IVP):
    def __init__ (self, t0: float, y0: np.ndarray, T: float, a: float, b: float, c: float, d: float):
        super ().__init__(t0 = t0, T = T, y0 = y0)
        self.a = a
        self.b = b
        self.c = c
        self.d = d

    def f(self, t: float, y: np.ndarray) -> np.ndarray:
        """
        Lokta-Volterra model function.
        """
        y0 = self.a*y[0] - self.b*y[0]*y[1]
        y1 = self.c*y[0]*y[1] - self.d*y[1]

        return np.array([y0,y1])




class vanderPol(IVP):
    def __init__ (self, t0: float, y0: np.ndarray, T: float, mu: float):
        super ().__init__(t0 = t0, T = T, y0 = y0)
        self.mu = mu

    def f(self, t: float, y: np.ndarray) -> np.ndarray:
        """
        van der Pol equation. 
        """
        y0 = y[1]
        y1 = self.mu*(1-y[0]**2)*y[1] - y[0]

        return np.array([y0,y1])



    
class Solver:
    """
    Class representing a numerical solver for an IVP.
    ------
    INPUTS
    ------
    ivp : IVP
        An instance of the IVP class representing the initial value problem.
    N : int
        The number of time steps.
    tol : float
        The error tolerance used by adaptive step-size control.
    """
    def __init__(self, ivp: IVP, N: int, 
                tol: float = 1e-6, adaptative: bool=False):
        self.ivp = ivp
        self.N = N
        self.grid = np.linspace(self.ivp.t0, self.ivp.T, N + 1)
        self.h = (self.ivp.T - self.ivp.t0) / N
        self.u = np.zeros((N + 1, len(self.ivp.y0)))
        self.u[0] = self.ivp.y0
        self.adapt = adaptative
        
        # Adaptative step initialize parameters
        if self.adapt:          
            self.tol = tol
            self.N = 1

            T = self.ivp.T
            t0 = self.ivp.t0
            y0 = self.u[0]

            self.grid = np.array([t0])
            self.u = np.array([y0])
            self.h = ( np.abs(T-t0)*(self.tol**(1/self.k)) )/ \
                ( 100 + 100*np.linalg.norm(self.ivp.f(t0,y0)) )

    def step(self, tn: float, un: np.ndarray) -> np.ndarray:
        """
        Solves one step of the discrete IVP. 
        The step method must be implemented by subclasses of Solver.
        """
        raise NotImplementedError("The step method must be implemented")

    def integrate(self):
        """
        Integrate the discrete IVP
        """
        if not self.adapt:
            for i in range(self.N):
                self.u[i + 1] = self.step(tn = self.grid[i], un = self.u[i])
        else:
            stop = False
            while not stop:
                self.N += 1
                new_grid_val = self.h+self.grid[-1]
                if new_grid_val > self.ivp.T:
                    new_grid_val = self.ivp.T
                    self.h = self.ivp.T-self.grid[-1]
                    stop = True

                new_u_val = self.step(tn = self.grid[-1], un = self.u[-1])
                self.u = np.vstack((self.u, new_u_val))
                self.grid = np.append(self.grid,new_grid_val)

                self.newstep()



    def newstep(self):
        """Computes the next step size from the current and previous error estimates."""
        h_new = (
                (self.tol / self.errest) ** (2 / (3 * self.k))
                * (self.tol / self.errestold) ** (-1 / (3 * self.k))
                * self.h
            )
        self.errestold = self.errest
        self.h = h_new
        if not np.isfinite(h_new) or h_new <= 0:
            raise RuntimeError(f"Step size update must be positive or finite."+
                               f"\nUpdate:\n{h_new}")




class ExplicitEuler(Solver):
    def __init__ (self, ivp: IVP, N: int):
        super ().__init__(ivp = ivp, N = N)
        
    def step(self, tn: float, un: np.ndarray) -> np.ndarray:
        return un + self.h * self.ivp.f(t = tn, y = un)




class ImplicitEuler(Solver):
    def __init__ (self, ivp: IVP, N: int):
        super ().__init__(ivp = ivp, N = N)
        
    def step(self, tn: float, un: np.ndarray) -> np.ndarray:
        A = self.ivp.A 
        return scipy.linalg.solve(np.eye(A.shape[0]) - self.h * A, un)




class Trapezoidal(Solver):
    def __init__ (self, ivp: IVP, N: int):
        super ().__init__(ivp = ivp, N = N)
        
    def step(self, tn: float, un: np.ndarray) -> np.ndarray:
        A = self.ivp.A 
        return scipy.linalg.solve(np.eye(A.shape[0]) - 0.5 * self.h * A, un + 0.5 * self.h * (A @ un))




class RK4(Solver):
    def __init__ (self, ivp: IVP, N: int):
        super ().__init__(ivp = ivp, N = N)
        
    def step(self, tn: float, un: np.ndarray) -> np.ndarray:
        f = self.ivp.f
        h = self.h
        y1 = f(tn, un)
        y2 = f(tn + h/2, un + h/2 * y1)
        y3 = f(tn + h/2, un + h/2 * y2)
        y4 = f(tn + h, un + h * y3)

        return un + h/6 * (y1 + 2*y2 + 2*y3 + y4)




class RK34(Solver):
    def __init__ (self, ivp: IVP, N: int, tol: float=1e-6, adaptative: bool=False):
        self.errest = None    # Initialize the error estimate attribute
        self.errestold = tol  # Initialize the previous error estimate attribute
        self.k = 4            # Order of local truncation error
        super ().__init__(ivp = ivp, N = N, tol = tol, adaptative= adaptative)
        
        
    def step(self, tn: float, un: np.ndarray) -> np.ndarray:
        f = self.ivp.f
        h = self.h
        y1 = f(tn, un)
        y2 = f(tn + h/2, un + h/2 * y1)
        y3 = f(tn + h/2, un + h/2 * y2)
        z3 = f(tn + h, un - h * y1 + 2 * h * y2)  
        y4 = f(tn + h, un + h * y3)

        local_error_est = h/6 * (2*y2 + z3 - 2*y3 - y4)
        self.errest = np.linalg.norm(local_error_est)

        return un + h/6 * (y1 + 2*y2 + 2*y3 + y4)



class BDF4(Solver):
    def __init__ (self, ivp: IVP, N: int):
        super ().__init__(ivp = ivp, N = N)
        self.n = 1

    def step(self, tn: float, un: np.ndarray) -> np.ndarray:
        if self.n < 4:
            return self.RK4_step(tn,un)
        else:
            return self.BDF_step(tn,un)
        

    def RK4_step(self, tn: float, un: np.ndarray) -> np.ndarray:
        f = self.ivp.f
        h = self.h
        y1 = f(tn, un)
        y2 = f(tn + h/2, un + h/2 * y1)
        y3 = f(tn + h/2, un + h/2 * y2)
        y4 = f(tn + h, un + h * y3)

        self.n += 1
        return un + h/6 * (y1 + 2*y2 + 2*y3 + y4)

    def BDF_step(self, tn: float, un: np.ndarray) -> np.ndarray:
        n = self.n
        f = self.ivp.f
        h = self.h

        c1 = (48/25) * self.u[n-1]
        c2 = (-36/25) * self.u[n-2]
        c3 = (16/25) * self.u[n-3]
        c4 = (-3/25) * self.u[n-4]

        F = lambda x: x - c1 - c2 - c3 - c4 - (12*h/25)*f(tn+h, x)

        self.n += 1

        return scipy.optimize.fsolve(func=F, x0=un)



class Evaluator():
    """
    Class for evaluating errors of a numerical method on an IVP.
    Class should be called with an initialized IVP class,
    and an unitialized Solver class.
    """
    def __init__(self, ivp: IVP, solver: Solver):
        self.ivp = ivp
        self.solver = solver

    def errvstime(self,N: int,relative: bool=False) -> tuple[np.ndarray, np.ndarray]:
        """
        Computes the error between the numerical solution and the exact solution at each time step.
        """
        if not hasattr(self.ivp, 'exact'):
            raise NotImplementedError("The exact solution method must be implemented in the IVP class.")
        
        solver = self.solver(ivp = self.ivp, N = N)
        solver.integrate()
        
        exact_solution = np.array([self.ivp.exact(t) for t in solver.grid])
        error = np.linalg.norm(solver.u - exact_solution, axis=1)

        if relative:
            error /= np.linalg.norm(exact_solution, axis=1)

        return solver.grid, error

    def errvsh(self, N: np.array, relative: bool=False) -> tuple[np.ndarray, np.ndarray]:
        """
        Computes the error between the numerical solution and the exact solution 
        in the final step for different fixed step sizes.
        """
        if not hasattr(self.ivp, 'exact'):
            raise NotImplementedError("The exact solution method must be implemented in the IVP class.")
        
        errors = []
        hs = []
        
        for n in N:
            solver = self.solver(ivp = self.ivp, N = n)
            solver.integrate()
            
            exact_solution = self.ivp.exact(solver.grid[-1])
            error = np.linalg.norm(solver.u[-1] - exact_solution)  # Error at final time
            
            if relative:
                error /= np.linalg.norm(exact_solution)
            
            errors.append(error)
            hs.append(solver.h)
        
        return np.array(hs), np.array(errors)
    



## BVP OBJECTS
class BC:
    def __init__(self,value):
        self.value = value




class Dirichlet(BC):
    def __init__(self, value):
        super().__init__(value)




class Neumann(BC):
    def __init__(self, value):
        super().__init__(value)




class Robin(BC):
    def __init__(self, value, alpha):
        super().__init__(value)
        self.alpha = alpha




def FDMd2dx(L: float, BCleft: BC, BCright: BC, N: int = 100):
    grid = np.linspace(0, L , N + 2)
    dx = L/(N+1)
    BCcorr = np.zeros(N)
    A = np.diag(np.ones(N-1),-1) -2*np.diag(np.ones(N),0) + np.diag(np.ones(N-1),1)

    # left boundary condition
    if isinstance(BCleft, Neumann):
        A[0,0] = -2/3
        A[0,1] = 2/3
        alpha = -(2/3)*dx*BCleft.value
    else:
        alpha = BCleft.value
    # right boundary condition
    if isinstance(BCright, Neumann):
        A[-1,-1] = -2/3
        A[-1,-2] = 2/3
        beta = (2/3)*dx*BCright.value
    else:
        beta = BCright.value

    # correction array
    BCcorr[0] = alpha
    BCcorr[-1] = beta

    return dx, grid[1:-1], A, BCcorr




def FDMSturmLiouville(q:FunctionType, L: float, BCleft: BC, BCright: BC, N: int = 100):
    grid = np.linspace(0, L , N + 2)
    dx = L/(N+1)
    BCcorr = np.zeros(N)
    A = np.diag(np.ones(N-1),-1) -2*np.diag(np.ones(N),0) + np.diag(np.ones(N-1),1)    
    # left boundary condition
    if isinstance(BCleft, Neumann):
        A[0,0] = -2/3
        A[0,1] = 2/3
        alpha = -(2/3)*dx*BCleft.value
    else:
        alpha = BCleft.value
    # right boundary condition
    if isinstance(BCright, Neumann):
        A[-1,-1] = -2/3
        A[-1,-2] = 2/3
        beta = (2/3)*dx*BCright.value
    else:
        beta = BCright.value

    # correction array
    BCcorr[0] = alpha
    BCcorr[-1] = beta

    qM = np.diag( np.array ( [q(x) for x in grid[1:-1]] ), 0)
    A = (1/dx**2)*A + qM

    return dx, grid[1:-1], A, BCcorr




def eig(A: np.array, normalize: bool = True, parity=False):
    E, V = scipy.linalg.eig(A)
    ind = np.argsort(np.abs(E))
    E = E[ind]
    V = V[:,ind]
    if normalize:
        V = V / np.max(np.abs(V), axis=0)

    # If the first significant entry of an eigenvector is negative, 
    # multiply the eigenvector by -1
    for k in range(V.shape[1]):
        i = np.flatnonzero(np.abs(V[:, k]) > 1e-12)[0]
        if V[i, k] < 0:
            V[:, k] *= -1

    return E, V




def SSE_solver(V:FunctionType, L: float, BCleft: BC, BCright: BC, N: int = 100):
    dx, grid, A, BCcorr = FDMSturmLiouville(lambda x: -V(x), L, BCleft, BCright, N)
    E, V = eig(A, normalize=False)
    E = -E
    D = np.zeros((V.shape[0], V.shape[1]))
    for k in range(V.shape[1]):
        norm = np.sqrt(np.sum(V[:, k]**2)*dx)
        V[:, k] /= norm
        V[:, k] = V[:, k]
        D[:,k] = V[:,k]*V[:,k]
    return E, V, D



#PDEs
class Diffussion(Solver):
    def __init__ (self, Nt: int, Nx: int, L: float, T: float, g: FunctionType,
                  eps: float = 1.0):
        dx, grid, A, BCcorr = FDMd2dx(
            L=L, BCleft=Dirichlet(0), BCright=Dirichlet(0), N = Nx)
        ivp = Generic(t0=0, y0=g(grid), T=T, g=None)
        self.Tx = eps*(1/dx**2)*A
        self.dx = dx
        self.grid = grid
        super ().__init__(ivp = ivp, N = Nt)


    def step(self, tn: float, un: np.ndarray) -> np.ndarray:
        return un + self.h * self.Tx @ un



class Diffussion_trapezoid(Solver):
    def __init__ (self, Nt: int, Nx: int, L: float, T: float, g: FunctionType,
                  eps: float = 1.0):
        dx, grid, A, BCcorr = FDMd2dx(
            L=L, BCleft=Dirichlet(0), BCright=Dirichlet(0), N = Nx)
        ivp = Generic(t0=0, y0=g(grid), T=T, g=None)
        self.Tx = eps*(1/dx**2)*A
        self.dx = dx
        self.grid = grid
        super ().__init__(ivp = ivp, N = Nt)


    def step(self, tn: float, un: np.ndarray) -> np.ndarray:
        Id = np.eye(self.Tx.shape[0])
        Txs = 0.5*self.h*self.Tx
        b = (Id+Txs)@ un
        return scipy.linalg.solve(Id-Txs,b)