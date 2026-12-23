function ns = hc_node_stats(Y, W)
%HC_NODE_STATS Sufficient statistics of the observations (rows: LR-HR pairs, columns: frequency bins).
%   W: weights of the observations; 0 stands for a missing one.
if nargin < 2, W = ones(size(Y)); end
ns.n = sum(W > 0, 1);
ns.sw = sum(W, 1);
ns.swy = sum(W .* Y, 1);
ns.swyy = sum(W .* Y .^ 2, 1);
ns.slogw = sum(log(W + (W <= 0)), 1);
end
