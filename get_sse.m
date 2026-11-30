function sse = get_sse(ssy, c_var_coefs, qf)
% Residual sum of squares under the Zellner-Siow prior, ssy - c qf, with
% c = var_coefs / (var_coefs + 1).  Because qf <= ssy (a projection) and
% 0 <= c <= 1, sse = (1 - c) ssy + c (ssy - qf) >= (1 - c) ssy.  The
% subtraction loses all its digits when the fit is nearly exact and c is
% nearly 1, and can then come out negative (NaN s2, a frozen chain); the
% bound, computed without cancellation, is used instead.  In exact
% arithmetic the bound never binds, so draws are otherwise unchanged.
sse = max(ssy - c_var_coefs .* qf, (1 - c_var_coefs) .* ssy);
end
