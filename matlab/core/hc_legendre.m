function [x, w] = hc_legendre(n)
%HC_LEGENDRE Nodes and weights of the n-point Gauss-Legendre rule on [-1, 1] (Golub and Welsch).
k = 1:n - 1; b = k ./ sqrt(4 * k .^ 2 - 1);
[V, D] = eig(diag(b, 1) + diag(b, -1));
[x, i] = sort(diag(D)); w = 2 * V(1, i)' .^ 2;
end
