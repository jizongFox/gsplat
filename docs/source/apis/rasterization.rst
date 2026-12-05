Rasterization
===================================

3DGS
------

.. currentmodule:: gsplat

Given a set of 3D gaussians parametrized by means :math:`\mu \in \mathbb{R}^3`, covariances 
:math:`\Sigma \in \mathbb{R}^{3 \times 3}`, colors :math:`c`, and opacities :math:`o`, we first 
compute their projected means :math:`\mu' \in \mathbb{R}^2` and covariances 
:math:`\Sigma' \in \mathbb{R}^{2 \times 2}` on the image planes. Then we sort each gaussian such 
that all gaussians within the bounds of a tile are grouped and sorted by increasing 
depth :math:`z`, and then render each pixel within the tile with alpha-compositing. 

Note, the 3D covariances are reparametrized with a scaling matrix 
:math:`S = \text{diag}(\mathbf{s}) \in \mathbb{R}^{3 \times 3}` represented by a 
scale vector :math:`s \in \mathbb{R}^3`, and a rotation matrix 
:math:`R \in \mathbb{R}^{3 \times 3}` represented by a rotation 
quaternion :math:`q \in \mathcal{R}^4`:

.. math::
   
   \Sigma = RSS^{T}R^{T}

The projection of 3D Gaussians is approximated with the Jacobian of the perspective 
projection equation:

.. math::

    J = \begin{bmatrix}
        f_{x}/z & 0 & -f_{x} t_{x}/z^{2} \\
        0 & f_{y}/z & -f_{y} t_{y}/z^{2} \\
        0 & 0 & 0
    \end{bmatrix}

.. math::

    \Sigma' = J W \Sigma W^{T} J^{T}

Where :math:`[W | t]` is the world-to-camera transformation matrix, and :math:`f_{x}, f_{y}`
are the focal lengths of the camera.

.. autofunction:: rasterization

2DGS
------

Each 2D Gaussian (surfel) is a disk in its own tangent plane. It is parametrized by a center
:math:`\mathbf{p}_k \in \mathbb{R}^3`, a rotation :math:`[\mathbf{t}_u, \mathbf{t}_v, \mathbf{t}_w]`
(from the quaternion) whose first two columns are the unit tangent axes and whose third column is
the normal, and two scales :math:`s_u, s_v` (the third scale is unused). The point with local
coordinates :math:`(u, v)` is :math:`\mathbf{p}_k + u s_u \mathbf{t}_u + v s_v \mathbf{t}_v`, with
weight :math:`\exp(-(u^2 + v^2)/2)`.

For a camera with world-to-camera rotation :math:`R`, translation :math:`\mathbf{t}` and intrinsics
:math:`K`, the ray transform

.. math::

    M = K \begin{bmatrix} R s_u \mathbf{t}_u & R s_v \mathbf{t}_v & R \mathbf{p}_k + \mathbf{t} \end{bmatrix}
    \in \mathbb{R}^{3 \times 3}

maps splat coordinates :math:`(u, v, 1)` to homogeneous pixel coordinates :math:`(xz, yz, z)`, where
:math:`z` is the camera-space depth. It is returned as ``ray_transforms`` (row-major); its rows are
written :math:`M_u, M_v, M_w`.

**Bounding box.** The 1-sigma circle :math:`u^2 + v^2 = 1` projects to an ellipse. Define the symmetric
:math:`3 \times 3` matrix :math:`S = M \,\mathrm{diag}(1, 1, -1)\, M^T`, the dual conic of that ellipse, with entries
:math:`S_{ij}`. A screen line :math:`\mathbf{l}`, i.e. :math:`l_0 x + l_1 y + l_2 = 0`, is tangent to the ellipse iff
:math:`\mathbf{l}^T S \mathbf{l} = 0`.
The vertical tangents :math:`x = a` solve :math:`S_{22} a^2 - 2 S_{02} a + S_{00} = 0`, so the
ellipse center and the squared half width are

.. math::

    x_c = \frac{S_{02}}{S_{22}}, \qquad
    \Delta x^2 = x_c^2 - \frac{S_{00}}{S_{22}},

and likewise for :math:`y` with :math:`S_{11}, S_{12}`. ``means2d`` is this ellipse center (not the
projection of the splat center), and the radius is three times the larger half extent.

**Ray-splat intersection.** A pixel :math:`(x, y)` lies on the screen lines :math:`(-1, 0, x)` and
:math:`(0, -1, y)`. Pulled back to the splat plane, they become

.. math::

    \mathbf{h}_u = M^T (-1, 0, x)^T = x M_w - M_u, \qquad
    \mathbf{h}_v = M^T (0, -1, y)^T = y M_w - M_v,

and the intersection is :math:`\boldsymbol{\zeta} = \mathbf{h}_u \times \mathbf{h}_v`, i.e.
:math:`(u, v) = (\zeta_0 / \zeta_2, \zeta_1 / \zeta_2)`. The weight is
:math:`\exp(-\tfrac{1}{2} \min(u^2 + v^2, \, 2 \lVert (x, y) - \text{means2d} \rVert^2))`, where the
second term is a screen-space low-pass filter. The splats of each tile are sorted by center depth
and alpha-composited as in 3DGS.

A detailed tutorial in Chinese is in ``docs/2DGS_TUTORIAL_CN.md``.

.. autofunction:: rasterization_2dgs