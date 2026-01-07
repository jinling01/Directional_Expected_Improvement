%% 
clearvars;clc;close all;
% objective function
fun_name = 'Ellipsoid';
% number of variables
num_vari = 100;
% number of initial design points
num_initial = 200;
% number of maximum iterations
max_iteration = 800;
% number of search directions
num_directions = 32;
% lower and upper bounds
lower_bound = -5.12*ones(1,num_vari);
upper_bound = 5.12*ones(1,num_vari);
% initial design
sample_x = lhsdesign(num_initial,num_vari).*(upper_bound-lower_bound)+lower_bound;
sample_y = feval(fun_name,sample_x);
evaluation = size(sample_x,1);
iteration = 1;
[fmin,ind] = min(sample_y);
xmin = sample_x(ind,:);
fmin_record(iteration,1)  = fmin;
fprintf('DEI-BO on %d-D %s, iteration: %d, evaluation: %d, best: %0.4g\n',num_vari,fun_name,iteration-1,evaluation,fmin);
while iteration <= max_iteration
     % train GP models
    GP_model = GP_train(sample_x,sample_y,lower_bound,upper_bound,1,0.01,100);
    eita_best = zeros(num_directions,1);
    EI = zeros(num_directions,1);
    % generate multiple directions
    temp = randn(num_directions,num_vari);
    direction = temp./sqrt(sum(temp.^2,2));
    eita_max = min(max((upper_bound-xmin)./direction,(lower_bound-xmin)./direction),[],2);
    search_grid = 100;
    % optimize the directional expected improvemnet function for each search direction
    for ii = 1:num_directions
        search_points = linspace(0,eita_max(ii),search_grid)';
        [EI(ii),temp_index] = max(Infill_DEI(search_points,GP_model,fmin,xmin,direction(ii,:)));
        eita_best(ii) = search_points(temp_index);
    end
    % choose the highest DEI function value to identify the final query point
    [max_EI,index] = max(EI);
    infill_x = xmin + direction(index,:)*eita_best(index);
    % evaluate the fitness of the acquisition point
    infill_y = feval(fun_name,infill_x);
    sample_x = [sample_x;infill_x];
    sample_y = [sample_y;infill_y];
    iteration = iteration + 1;
    evaluation = evaluation + size(infill_x,1);
    [fmin,ind] = min(sample_y);
    xmin = sample_x(ind,:);
    fmin_record(iteration,1) = fmin;
    fprintf('DEI-BO on %d-D %s, iteration: %d, evaluation: %d, best: %0.4g\n',num_vari,fun_name,iteration-1,evaluation,fmin)
end
