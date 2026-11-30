classdef qf_info
    properties
        dim
        chol
        ls_est
        qf
        fullrank
        inv_chol
    end

    methods

        function obj = qf_info(BtB, Bty, intercept)
            % Get the quadratic form y'X solve(X'X) X'y,
            % as well as least squares beta and cholesky of X'X.
            % A basis is rejected (fullrank = false) when its columns are
            % nearly collinear: when the condition number of B with unit
            % columns, estimated by 1 / RCOND of R diag(1 ./ sqrt(diag(X'X))),
            % exceeds MAXCOND.  The test is scale-invariant, so columns of
            % very different size (the intercept against a ReLU ridge) are
            % not mistaken for collinear ones, and a nearly collinear set
            % cannot pass on its pivots alone, as it could under the old
            % ratio of Cholesky diagonal entries.  Beyond MAXCOND = 1e6
            % (1e12 for X'X) the normal equations lose most of their digits:
            % on one such basis, with cond(B) = 1e8, the least-squares
            % residual came out 0.82 against 0.024, and qf > ssy.
            % INTERCEPT is kept for the callers' signature; the scaling
            % makes the intercept need no special treatment.
            maxcond = 1e6;

            % qf is set to NaN on failure so that callers' ~isnan(qf) guard is
            % explicit rather than relying on the behaviour of if on an empty.
            try
                R = chol(BtB);
            catch
                obj.fullrank = false;
                obj.qf = nan;
                return
            end

            dr = diag(R);
            if length(dr) > 1 && 1 / rcond(R ./ sqrt(diag(BtB))') > maxcond
                obj.fullrank = false;
                obj.qf = nan;
                return
            end

            tmp1 = (R')\Bty;
            bhat = R\tmp1;
            qf = Bty' * bhat;
            obj.dim = length(dr);
            obj.chol = R;
            obj.ls_est = bhat;
            obj.qf = qf;
            obj.fullrank = true;
        end

        function obj = get_inv_chol(obj)
            obj.inv_chol = obj.chol\eye(obj.dim);
        end

        function obj = update_y(obj, Bty)
            % Least squares beta and quadratic form for a new X'y, reusing
            % the Cholesky factor (and its inverse), which depend only on X.
            tmp1 = (obj.chol')\Bty;
            obj.ls_est = obj.chol\tmp1;
            obj.qf = Bty' * obj.ls_est;
        end
    end
end
