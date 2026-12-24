function a = hc_polish(a, normal_equations)
%HC_POLISH Gauss-Newton steps from a converged least-squares solution, without a test of the error.
%   Close to the minimum the squared error changes by less than its own rounding error, so a test "is the
%   error smaller?" is decided by rounding and the solution differs from processor to processor from the
%   eighth digit on.  The gradient has no such limit.  [H, g] = normal_equations(a) are J'J and J'r.
%   The first step must be small and every step smaller than the last (filter_learning.polish, docs/04, Sect. 4.4).
last = 1e-4;
for k = 1:6
    [H, g] = normal_equations(a);
    if rcond(H) < 1e-14, break; end                      % a coefficient about which the image says nothing
    d = H \ g;
    if ~(max(abs(d)) < 0.5 * last), break; end
    a = a + d; last = max(abs(d));
end
end
