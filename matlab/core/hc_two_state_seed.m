function z = hc_two_state_seed(spec, blue, red, p_blue)
%HC_TWO_STATE_SEED Blue (1) / red (2) seed of every grid bin by Bayes' rule, Eq. (2).
%   blue = [9 8], red = [9 21]: (mean, variance) on the 16-point Daub-8 grid.
if nargin < 2, blue = [9 8]; end
if nargin < 3, red = [9 21]; end
if nargin < 4, p_blue = 0.5; end
q = 9 + (0:spec.M-1)' * (spec.scale / 2) * (8 / spec.M);
lb = log(p_blue) - 0.5 * log(2 * pi * blue(2)) - (q - blue(1)) .^ 2 / (2 * blue(2));
lr = log(1 - p_blue) - 0.5 * log(2 * pi * red(2)) - (q - red(1)) .^ 2 / (2 * red(2));
z = 1 + (lr >= lb);
end
