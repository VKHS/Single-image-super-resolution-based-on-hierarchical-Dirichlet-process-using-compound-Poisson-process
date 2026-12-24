function out = hc_tight_bank(bank, s, m, tol)
%HC_TIGHT_BANK The tight frame closest to a filter bank with s filters (dwt.tight_bank; docs/11, Proposition 20).
%   A denoiser that subtracts the synthesis of the coefficients it removed needs a bank whose synthesis after
%   analysis is the identity.  At every frequency the responses F_b(w + 2 pi k / s) / sqrt(s) form an s x s matrix;
%   its polar factor is the closest unitary one.  The filters are cut where they fall below tol times the largest value.
if nargin < 3, m = 2048; end
if nargin < 4, tol = 1e-6; end
nb = numel(bank); L = numel(bank{1}); n = s * m;
F = zeros(nb, n);
for b = 1:nb, F(b, :) = fft(bank{b}(:).', n); end
T = zeros(nb, n);
lo = inf; hi = 0;
for w = 1:m
    k = w + (0:s-1) * m;
    [U, D, V] = svd(F(:, k), 'econ');
    d = diag(D); lo = min(lo, d(end)); hi = max(hi, d(1));
    T(:, k) = sqrt(s) * (U * V');
end
if lo <= 1e-4 * hi, error('the bank loses a frequency: no tight frame is close to it'); end
c = floor((n - L) / 2);
f = circshift(real(ifft(T, [], 2)), [0, c]);              % the old filter starts at c + 1
big = max(abs(f), [], 1);
R = c + 1 - find(big > tol * max(big), 1);
out = cell(1, nb);
for b = 1:nb, out{b} = f(b, c + 1 - R:c + L + R); end
end
