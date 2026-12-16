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




class TrapezoidalRule(Solver):
    """
    Trapezoidal rule for linear IVPs y' = A y (Project 0, last task):
        (I - h/2 A) u_{n+1} = (I + h/2 A) u_n
    A and h are constant, so the matrix (I - h/2 A) is LU-factorized once
    and the factorization is reused in every step (Project 3 has many steps).
    """
    def __init__ (self, ivp: IVP, N: int):
        super ().__init__(ivp = ivp, N = N)
        self._lu = None

    def step(self, tn: float, un: np.ndarray) -> np.ndarray:
        A = self.ivp.A
        if self._lu is None:
            self._lu = scipy.linalg.lu_factor(np.eye(A.shape[0]) - 0.5 * self.h * A)
        return scipy.linalg.lu_solve(self._lu, un + 0.5 * self.h * (A @ un))


Trapezoidal = TrapezoidalRule   # old name, so the Project 0-2 notebooks still work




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




FDMd2dx2 = FDMd2dx   # name used in the Project 2/3 instructions




############################################################################
#                                PROJECT 3                                 #
#   Everything below is built on the Project 0/1 classes above:            #
#   the PDE is turned into an IVP (LTE: U' = A U) with the FDM matrices    #
#   from Project 2, and the old solvers do the time stepping.              #
############################################################################


## ---------------------------------------------------------------- matrices

def FDMddx(L: float, BCleft: BC, BCright: BC, N: int = 100):
    """
    Task 3.1. Same as FDMd2dx but for d/dx (central differences).
    Like FDMd2dx, the matrix is returned WITHOUT the scaling, so
        S_dx = A / (2*dx)        and        u_x ≈ (A @ u + BCcorr) / (2*dx).
    Neumann boundaries eliminate the boundary value with the same one-sided
    2nd-order formula as FDMd2dx:  u_0 = (4u_1 - u_2 - 2 dx alpha)/3.
    """
    grid = np.linspace(0, L, N + 2)
    dx = L/(N+1)
    BCcorr = np.zeros(N)
    A = -np.diag(np.ones(N-1), -1) + np.diag(np.ones(N-1), 1)

    # left boundary condition
    if isinstance(BCleft, Neumann):
        A[0,0] = -4/3
        A[0,1] = 4/3
        alpha = (2/3)*dx*BCleft.value
    else:
        alpha = -BCleft.value
    # right boundary condition
    if isinstance(BCright, Neumann):
        A[-1,-1] = 4/3
        A[-1,-2] = -4/3
        beta = (2/3)*dx*BCright.value
    else:
        beta = BCright.value

    # correction array
    BCcorr[0] = alpha
    BCcorr[-1] = beta

    return dx, grid[1:-1], A, BCcorr




def FDMperiodic(L: float, N: int):
    """
    Periodic grid x_j = (j-1)*dx, j = 1..N, dx = L/N  (x = L is the same point as x = 0).
    Returns the unscaled circulant matrices for d2/dx2 and d/dx:
        T_dx = T / dx**2,     S_dx = S / (2*dx)
    """
    dx = L/N
    grid = dx*np.arange(N)
    T = np.diag(np.ones(N-1), -1) - 2*np.eye(N) + np.diag(np.ones(N-1), 1)
    T[0,-1] = T[-1,0] = 1
    S = -np.diag(np.ones(N-1), -1) + np.diag(np.ones(N-1), 1)
    S[0,-1] = -1
    S[-1,0] = 1
    return dx, grid, T, S




def with_boundary(U: np.ndarray, BCleft: BC, BCright: BC, dx: float) -> np.ndarray:
    """
    Add the boundary values to a solution matrix U of shape (time, interior x).
    Dirichlet: the given value. Neumann: the eliminated value
    u_0 = (4u_1 - u_2 - 2dx alpha)/3,  u_{N+1} = (4u_N - u_{N-1} + 2dx beta)/3.
    """
    U = np.atleast_2d(U)
    if isinstance(BCleft, Neumann):
        left = (4*U[:,0] - U[:,1] - 2*dx*BCleft.value)/3
    else:
        left = BCleft.value*np.ones(U.shape[0])
    if isinstance(BCright, Neumann):
        right = (4*U[:,-1] - U[:,-2] + 2*dx*BCright.value)/3
    else:
        right = BCright.value*np.ones(U.shape[0])
    return np.column_stack([left, U, right])




def with_periodic(U: np.ndarray) -> np.ndarray:
    """Append the missing value u(t, 1) = u(t, 0) for plotting (periodic BCs)."""
    U = np.atleast_2d(U)
    return np.column_stack([U, U[:,0]])




def rms(v: np.ndarray) -> float:
    """RMS norm (discrete L2 norm): sqrt(dx * sum v_j^2) with dx = 1/N."""
    return np.linalg.norm(v)/np.sqrt(len(v))




## ---------------------------------------------------------------- plotting

def plot_surface(tt, xx, U, title='', top=False, wireframe=False, ax=None):
    """
    3D plot as in the instructions. U has the Solver layout (time, x),
    i.e. one ROW per time step, so it is transposed to U[j,i] ≈ u(t_i, x_j).
    top=True gives the top-down view with time pointing up.
    """
    TT, XX = np.meshgrid(tt, xx)
    if ax is None:
        fig = plt.figure()
        ax = fig.add_subplot(projection='3d')
    # matplotlib only draws 50 lines per direction by default -> aliasing of waves
    counts = dict(rcount=min(len(xx), 200), ccount=min(len(tt), 200))
    if wireframe:
        ax.plot_wireframe(TT, XX, U.T, linewidth=0.5, **counts)
    else:
        ax.plot_surface(TT, XX, U.T, cmap=plt.colormaps['viridis'], **counts)
    ax.set_xlabel('t')
    ax.set_ylabel('x')
    ax.set_zlabel('u(t,x)')
    ax.set_title(title)
    if top:
        ax.view_init(90, 180, 0)
        ax.set_zticks([])
        ax.set_zlabel('')
    return ax




def plot_snapshots(tt, xx, U, times, title='', ax=None):
    """u(t, x) against x at a few chosen times."""
    if ax is None:
        fig, ax = plt.subplots()
    for t in times:
        i = np.argmin(np.abs(tt - t))
        ax.plot(xx, U[i], label=f't = {tt[i]:.3g}')
    ax.set_xlabel('x')
    ax.set_ylabel('u(t,x)')
    ax.set_title(title)
    ax.grid(True)
    ax.legend()
    return ax




## ------------------------------------------------- 2. diffusion  u_t = d u_xx

class DiffusionSolver(ExplicitEuler):
    """
    Task 2.1. Method of lines: U' = d T_dx U is a linear IVP (LTE from Project 0),
    so the explicit Euler class from Project 0 does all the time stepping.
    Nt = number of time steps (M in the instructions), Nx = interior points (N).
    """
    def __init__ (self, Nt: int, Nx: int, g: FunctionType, L: float = 1.0, T: float = 1.0,
                  d: float = 1.0, BCleft: BC = Dirichlet(0), BCright: BC = Dirichlet(0)):
        dx, x, A, BCcorr = FDMd2dx2(L=L, BCleft=BCleft, BCright=BCright, N=Nx)
        self.dx = dx
        self.x = x                       # interior spatial grid (self.grid is the time grid)
        self.xx = np.linspace(0, L, Nx + 2)
        self.BCleft, self.BCright = BCleft, BCright
        ivp = LTE(t0=0, y0=g(x), T=T, A=d*A/dx**2)
        super().__init__(ivp=ivp, N=Nt)
        self.mu = d*self.h/dx**2         # the CFL number  d*dt/dx^2

    def full(self) -> np.ndarray:
        """Solution including the boundary values, shape (Nt+1, Nx+2)."""
        return with_boundary(self.u, self.BCleft, self.BCright, self.dx)




class CrankNicolson(TrapezoidalRule):
    """
    Task 2.5. Crank-Nicolson = trapezoidal rule applied to U' = d T_dx U.
    Same set-up as DiffusionSolver, only the parent class is different.
    """
    def __init__ (self, Nt: int, Nx: int, g: FunctionType, L: float = 1.0, T: float = 1.0,
                  d: float = 1.0, BCleft: BC = Dirichlet(0), BCright: BC = Dirichlet(0)):
        dx, x, A, BCcorr = FDMd2dx2(L=L, BCleft=BCleft, BCright=BCright, N=Nx)
        self.dx = dx
        self.x = x
        self.xx = np.linspace(0, L, Nx + 2)
        self.BCleft, self.BCright = BCleft, BCright
        ivp = LTE(t0=0, y0=g(x), T=T, A=d*A/dx**2)
        super().__init__(ivp=ivp, N=Nt)
        self.mu = d*self.h/dx**2

    def full(self) -> np.ndarray:
        return with_boundary(self.u, self.BCleft, self.BCright, self.dx)




# Names used in Adri/P3/Diffusion.ipynb, so that notebook still runs
Diffussion = DiffusionSolver
Diffussion_trapezoid = CrankNicolson




## ------------------------------------ 3. convection-diffusion  u_t + a u_x = d u_xx

class ConvDiffSolver(TrapezoidalRule):
    """
    Task 3.2. U' = (d T_dx - a S_dx) U, solved with the trapezoidal rule.
    Homogeneous boundary conditions (Dirichlet(0) and/or Neumann(0)),
    so BCcorr = 0 and the semi-discretization is a pure LTE.
    """
    def __init__ (self, Nt: int, Nx: int, a: float, d: float, g: FunctionType,
                  L: float = 1.0, T: float = 1.0,
                  BCleft: BC = Dirichlet(0), BCright: BC = Dirichlet(0)):
        if BCleft.value != 0 or BCright.value != 0:
            raise ValueError("only homogeneous boundary conditions are implemented")
        dx, x, T2, _ = FDMd2dx2(L=L, BCleft=BCleft, BCright=BCright, N=Nx)
        _,  _, S1, _ = FDMddx(L=L, BCleft=BCleft, BCright=BCright, N=Nx)
        self.a, self.d = a, d
        self.dx = dx
        self.x = x
        self.xx = np.linspace(0, L, Nx + 2)
        self.BCleft, self.BCright = BCleft, BCright
        A = d*T2/dx**2 - a*S1/(2*dx)
        ivp = LTE(t0=0, y0=g(x), T=T, A=A)
        super().__init__(ivp=ivp, N=Nt)
        # mesh Peclet number |a| dx / d  (condition: < 2)
        self.mesh_Pe = np.inf if d == 0 else abs(a)*dx/d

    def full(self) -> np.ndarray:
        return with_boundary(self.u, self.BCleft, self.BCright, self.dx)




## ---------------------------------------- 4. advection  u_t + a u_x = 0 (periodic)

def LaxWendroffStep(U: np.ndarray, amu: float) -> np.ndarray:
    """
    Task 4.2. Right-hand side of (2), periodic BCs via np.roll:
        np.roll(U, 1)[j]  = U[j-1]     np.roll(U, -1)[j] = U[j+1]
    amu = a*dt/dx is the CFL (Courant) number.
    """
    return (amu/2*(1 + amu)*np.roll(U, 1)
            + (1 - amu**2)*U
            - amu/2*(1 - amu)*np.roll(U, -1))




class LaxWendroff(Solver):
    """
    Task 4.3. Not method of lines, so it inherits directly from Solver
    and only provides its own step. Periodic grid x_j = (j-1) dx, dx = 1/N.
    """
    def __init__ (self, Nt: int, Nx: int, a: float, g: FunctionType,
                  L: float = 1.0, T: float = 1.0):
        dx, x, _, _ = FDMperiodic(L, Nx)
        self.a = a
        self.dx = dx
        self.x = x
        self.xx = np.append(x, L)        # plotting grid, includes x = L
        ivp = Generic(t0=0, y0=g(x), T=T, g=None)
        super().__init__(ivp=ivp, N=Nt)
        self.amu = a*self.h/dx           # CFL number

    def step(self, tn: float, un: np.ndarray) -> np.ndarray:
        return LaxWendroffStep(un, self.amu)

    def full(self) -> np.ndarray:
        return with_periodic(self.u)

    def norms(self) -> np.ndarray:
        """RMS norm of the computed values at every time step."""
        return np.array([rms(v) for v in self.u])




## ------------------------------------- 5. viscous Burgers  u_t + u u_x = d u_xx

def LW(U: np.ndarray, dt: float, dx: float) -> np.ndarray:
    """
    Task 5.3. Lax-Wendroff step for the inviscid Burgers equation u_t = -u u_x:
        u(t+dt) ≈ u - dt u u_x + dt^2/2 (2 u u_x^2 + u^2 u_xx)
    with symmetric (periodic) differences for u_x and u_xx.
    """
    Up = np.roll(U, -1)              # U_{k+1}
    Um = np.roll(U, 1)               # U_{k-1}
    ux = (Up - Um)/(2*dx)
    uxx = (Up - 2*U + Um)/dx**2
    return U - dt*U*ux + dt**2/2*(2*U*ux**2 + U**2*uxx)




class InviscidBurgers(Solver):
    """Only the LW part (d = 0). Used to test LW against the exact solution."""
    def __init__ (self, Nt: int, Nx: int, g: FunctionType, L: float = 1.0, T: float = 1.0):
        dx, x, _, _ = FDMperiodic(L, Nx)
        self.dx, self.x, self.xx = dx, x, np.append(x, L)
        super().__init__(ivp=Generic(t0=0, y0=g(x), T=T, g=None), N=Nt)

    def step(self, tn: float, un: np.ndarray) -> np.ndarray:
        return LW(un, self.h, self.dx)

    def full(self) -> np.ndarray:
        return with_periodic(self.u)




class ViscousBurgersSolver(Solver):
    """
    Task 5.4. Splitting: first LW for u_t = -u u_x, then the trapezoidal rule for u_t = d u_xx:
        (I - d dt/2 T_dx) U^{n+1} = LW(U^n) + d dt/2 T_dx LW(U^n)
    The matrix is built and LU-factorized ONCE (not inside the step).
    """
    def __init__ (self, Nt: int, Nx: int, d: float, g: FunctionType,
                  L: float = 1.0, T: float = 1.0):
        dx, x, T2, _ = FDMperiodic(L, Nx)
        self.d = d
        self.dx, self.x, self.xx = dx, x, np.append(x, L)
        super().__init__(ivp=Generic(t0=0, y0=g(x), T=T, g=None), N=Nt)
        self.Tdx = T2/dx**2
        self.lu = scipy.linalg.lu_factor(np.eye(Nx) - d*self.h/2*self.Tdx)

    def step(self, tn: float, un: np.ndarray) -> np.ndarray:
        v = LW(un, self.h, self.dx)
        return scipy.linalg.lu_solve(self.lu, v + self.d*self.h/2*(self.Tdx @ v))

    def full(self) -> np.ndarray:
        return with_periodic(self.u)
