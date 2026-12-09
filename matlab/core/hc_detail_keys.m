function keys = hc_detail_keys(scale)
%HC_DETAIL_KEYS Detail bands (i, j) in the order of dwt.detail_keys (1-based filter indices).
keys = zeros(0, 2);
for i = 1:scale
    for j = 1:scale
        if i == 1 && j == 1, continue; end
        keys(end + 1, :) = [i j]; %#ok<AGROW>
    end
end
end
