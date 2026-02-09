from functools import partial
from gplearn.genetic import SymbolicRegressor, SymbolicTransformer
from gplearn import fitness
import os
import graphviz
import dill
from pdf2image import convert_from_path
import math

def gp_save_factor(my_cmodel_gp, factor_num=''):
    with open(f'./result/factor/factor{factor_num}.pickle', 'wb') as f:
        dill.dump(my_cmodel_gp, f)
    with open(f'./result/factor/factor{factor_num}.pickle', 'rb') as f:  # 读结果
        factor_rslt = dill.load(f)
    print(factor_rslt)
    dot_data = my_cmodel_gp._program.export_graphviz()  # 0.2 * 5
    graph = graphviz.Source(dot_data)
    graph.render(directory='result').replace('\\', '/')
    os.rename("./result/Source.gv", f"./result/factor/factor{factor_num}.gv")
    os.rename("./result/Source.gv.pdf", f"./result/factor/factor{factor_num}.pdf")
    images = convert_from_path(f"./result//factor/factor{factor_num}.pdf")
    images[0].save(f'./result/factor/factor{factor_num}.jpg', 'JPEG')

def score_func_supplement(y, y_pred, sample_weight):  # 加这行是因为fitness有对于参数个数的逻辑判断
    return y

def my_gplearn(function_set, score_func_basic, pop_num=100, gen_num=10, tour_num=10, random_state = 42, feature_names=None):
    # pop_num, gen_num, tour_num的几个可选值：500, 5, 50; 1000, 3, 20; 1000, 15, 100
    metric = fitness.make_fitness(function=score_func_basic, # function(y, y_pred, sample_weight) that returns a floating point number.
                        greater_is_better=True,  # 上述y是输入的目标y向量，y_pred是genetic program中的预测值，sample_weight是样本权重向量
                        wrap=False)  # 不保存，运行的更快 # gplearn.fitness.make_fitness(function, greater_is_better, wrap=True)

    return SymbolicRegressor(population_size=pop_num,  # 每一代公式群体中的公式数量 500，100
                              generations=gen_num,  # 公式进化的世代数量 10，3
                             # metric=metric,  # 适应度指标，这里是前述定义的通过 大于0做多，小于0做空的 累积净值/最大回撤 的评判函数
                             metric='pearson',
                              tournament_size=tour_num,  # 在每一代公式中选中tournament的规模，对适应度最高的公式进行变异或繁殖 50
                              function_set=function_set, 
                              const_range=(-1.0, 1.0),  # 公式中包含的常数范围
                              parsimony_coefficient='auto',
                              # 对较大树的惩罚,默认0.001，auto则用c = Cov(l,f)/Var( l), where Cov(l,f) is the covariance between program size l and program fitness f in the population, and Var(l) is the variance of program sizes.
                              stopping_criteria=100.0,  # 是对metric的限制（此处为收益/回撤）
                              init_depth=(2, 3),  # 公式树的初始化深度，树深度最小2层，最大6层
                              init_method='half and half',  # 树的形状，grow生分枝整的不对称，full长出浓密
                              p_crossover=0.8,  # 交叉变异概率 0.8
                              p_subtree_mutation=0.05,  # 子树变异概率
                              p_hoist_mutation=0.05,  # hoist变异概率 0.15
                              p_point_mutation=0.05,  # 点变异概率
                              p_point_replace=0.05,  # 点变异中每个节点进行变异进化的概率
                              max_samples=0.9,  # The fraction of samples to draw from X to evaluate each program on.
                              feature_names=feature_names, warm_start=False, low_memory=False,
                              n_jobs=1,
                              verbose=1,
                              random_state=random_state)



def my_gplearn_transf(function_set, score_func_basic, pop_num=5000, gen_num=15, tour_num=50, n_comp=5, random_state=42, feature_names=None):
    # pop_num, gen_num, tour_num的几个可选值：500, 5, 50; 1000, 3, 20; 1000, 15, 100
    metric = fitness.make_fitness(function=score_func_basic, # function(y, y_pred, sample_weight) that returns a floating point number.
                        greater_is_better=True,  # 上述y是输入的目标y向量，y_pred是genetic program中的预测值，sample_weight是样本权重向量
                        wrap=False)  # 不保存，运行的更快 # gplearn.fitness.make_fitness(function, greater_is_better, wrap=True)
    return SymbolicTransformer(population_size=pop_num,
                                generations=gen_num,
                                tournament_size=tour_num,
                                hall_of_fame=50,
                                n_components=n_comp,
                                function_set=function_set,
                                const_range=(-1.0, 1.0),  # 公式中包含的常数范围
                                parsimony_coefficient='auto',
                                stopping_criteria=100.0,  # 是对metric的限制（此处为收益/回撤）
                                init_depth=(1, 3),  # 公式树的初始化深度，树深度最小2层，最大6层
                                init_method='half and half',  # 树的形状，grow生分枝整的不对称，full长出浓密
                                p_crossover=0.5,  # 交叉变异概率 0.8
                                p_subtree_mutation=0.1,  # 子树变异概率
                                p_hoist_mutation=0.05,  # hoist变异概率 0.15
                                p_point_mutation=0.1,  # 点变异概率
                                max_samples=0.9,
                              #  max_samples=1.0,
                                feature_names=feature_names,
                                verbose=1,
                                random_state=random_state,
                                n_jobs=-1,
                                metric=metric,
                              #  metric = 'pearson'
                              # metric='spearman'
                                )

def gplearn_ex(function_set, feature_names=None):

    gp = SymbolicTransformer(
        generations=10,
        population_size=200,
        hall_of_fame=50,
        n_components=5,  # Keep top 5 best alphas
        function_set=function_set,
        parsimony_coefficient=0.0005,  # Penalize complexity lightly
        metric='spearman',  # Rank correlation is often better for trading signals than Pearson
        feature_names=feature_names,
        verbose=1,
        random_state=42,
        n_jobs=-1  # Use all CPU cores
    )

    return gp


def calculate_structural_population(n_features, binary_ops, unary_ops, init_depth=(1, 3), safety_factor=2):
    """
    Calculates the recommended population size using the Structural Capacity Bound.

    Logic:
    1. Compute the Search Space of Depth 1 (The Building Blocks).
    2. Multiply by Safety Factor (K) to prevent extinction of good blocks.
    3. Scale by the number of depth buckets gplearn uses.

    Parameters:
    -----------
    n_features : int
        Number of input columns (Features).
    binary_ops : int
        Count of operations taking 2 arguments (e.g., add, sub, mul, div).
    unary_ops : int
        Count of operations taking 1 argument (e.g., log, abs, neg, sqrt).
    init_depth : tuple
        The (min_depth, max_depth) setting in gplearn.
    safety_factor : float
        The "K" multiplier.
        K=1: Exactly cover the space (Risky).
        K=2: Double coverage (Recommended for Finance).
        K=5: Robust coverage (High memory usage).

    Returns:
    --------
    int : Recommended population size.
    """

    # ---------------------------------------------------
    # STEP 1: Calculate Depth 1 Search Space
    # ---------------------------------------------------
    # Binary Structure: Op(Feat, Feat) -> N_bin * N_feat * N_feat
    binary_space = binary_ops * (n_features ** 2)

    # Unary Structure: Op(Feat) -> N_un * N_feat
    unary_space = unary_ops * n_features

    total_depth_1_space = binary_space + unary_space

    # ---------------------------------------------------
    # STEP 2: Apply Safety Factor (Redundancy)
    # ---------------------------------------------------
    # We want K copies of the search space to exist in the Depth 1 bucket.
    target_depth_1_count = total_depth_1_space * safety_factor

    # ---------------------------------------------------
    # STEP 3: Adjust for gplearn Buckets
    # ---------------------------------------------------
    # gplearn splits the total population evenly across the depth range.
    # If init_depth=(1, 3), we have buckets for [1, 2, 3].
    # We need the Depth 1 bucket to hold 'target_depth_1_count'.

    min_d, max_d = init_depth

    if min_d > 1:
        print("WARNING: init_depth starts > 1. You are skipping Atomic Building Blocks!")
        # If min_depth is 2, the math is technically invalid because we can't
        # guarantee base blocks, but we proceed with the scaling logic.

    num_buckets = (max_d - min_d) + 1

    # Total Pop = (Required items in Bucket 1) * (Number of Buckets)
    total_population = target_depth_1_count * num_buckets

    return int(math.ceil(total_population))