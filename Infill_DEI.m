function y = Infill_DEI(x,model,fmin,xmin,direction)
new_x = xmin + x*direction;
[u,s] = GP_predict(new_x,model);
y = (fmin-u).*normcdf((fmin-u)./s)+s.*normpdf((fmin-u)./s);

end



