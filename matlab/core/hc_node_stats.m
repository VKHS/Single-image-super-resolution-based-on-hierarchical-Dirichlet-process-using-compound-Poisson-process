function ns = hc_node_stats(Y, W)
%HC_NODE_STATS Sufficient statistics of the observations (rows: LR-HR pairs, columns: frequency bins).
if nargin < 2, W = ones(size(Y)); end
ns.n = size(Y, 1) * ones(1, size(Y, 2));
ns.sw = sum(W, 1);
ns.swy = sum(W .* Y, 1);
ns.swyy = sum(W .* Y .^ 2, 1);
ns.slogw = sum(log(W), 1);
end
