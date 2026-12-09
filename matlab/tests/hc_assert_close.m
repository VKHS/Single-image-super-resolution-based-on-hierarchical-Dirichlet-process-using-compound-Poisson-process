function ok = hc_assert_close(name, a, b, tol)
%HC_ASSERT_CLOSE Compare two arrays; print the result and raise an error on failure.
a = double(a); b = double(b);
if ~isequal(size(a), size(b))
    error('hc:parity', '%s: size %s vs %s', name, mat2str(size(a)), mat2str(size(b)));
end
err = max(abs(a(:) - b(:)));
ok = err <= tol;
fprintf('  %-46s max|diff| = %.3g  (tol %.1g)  %s\n', name, err, tol, ternary(ok, 'ok', 'FAIL'));
if ~ok
    error('hc:parity', '%s differs: %g > %g', name, err, tol);
end
end

function s = ternary(c, a, b)
if c, s = a; else, s = b; end
end
