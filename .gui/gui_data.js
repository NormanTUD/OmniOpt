"use strict";

var model_data = [
	{
		id: 'BOTORCH_MODULAR',
		name: 'Default model',
		link: 'https://web.archive.org/web/20240715080430/https://proceedings.neurips.cc/paper/2020/file/f5b1b89d98b7286673128a5fb112cb9a-Paper.pdf'
	},
	{
		id: 'SOBOL',
		name: 'SOBOL: Quasi-random sequence',
		link: 'https://en.wikipedia.org/wiki/Sobol_sequence'
	},
	{
		id: 'TPE',
		name: 'TPE: Tree Parzen Estimator (hyperopt). Supports continuation.',
		link: 'https://proceedings.neurips.cc/paper_files/paper/2011/file/86e8f7ab32cfd12577bc2619bc635690-Paper.pdf',
		hide_in_custom_generation_strategy: true
	},
	{
		id: 'PSEUDORANDOM',
		name: 'PSEUDORANDOM: Uniformly random sequence. PSEUDORANDOM runs cannot be continued (yet).',
		link: 'https://en.wikipedia.org/wiki/Pseudorandomness',
		hide_in_custom_generation_strategy: true
	},
	{
		id: 'FACTORIAL',
		name: 'All possible combinations',
		link: 'https://ax.dev/docs/tutorials/factorial/'
	},
	{
		id: 'SAASBO',
		name: 'Sparse Axis-Aligned Subspace Bayesian Optimization',
		link: 'https://arxiv.org/pdf/2103.00349',
		italic: true,
		extra: ' for high-dimensional Bayesian Optimization, recommended for hundreds of dimensions'
	},
	{
		id: 'UNIFORM',
		name: 'Random (uniformly distributed)'
	},
	{
		id: 'BO_MIXED',
		name: 'Optimizes all range parameters once for each combination of choice parameters, then takes the optimum of those optima.',
		extra: 'The cost associated with this method grows with the number of combinations, and so it is only used when the number of enumerated discrete combinations is below some maximum value.'
	},
	{
		id: 'RANDOMFOREST',
		name: 'Random Forest',
		link: 'https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestRegressor.html',
		extra: ' Tree-based ensemble method often used as a baseline or benchmark. It is robust to overfitting and works well with default settings. Hyperparameters like number of trees, depth, and max features can be optimized.',
		hide_in_custom_generation_strategy: true
	},
	{
		id: 'EXTERNAL_GENERATOR',
		name: 'External Generator',
		//link: 'https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestRegressor.html',
		extra: ' Use an external program to create new hyperparameter points from previous data. Requires --external_generator to be set to a program that fulfills certain requirements. <a href="tutorials?tutorial=external_generator" target="_blank">See this tutorial on how to use external generators</a>. EXTERNAL_GENERATOR-runs cannot be continued (yet).',
		hide_in_custom_generation_strategy: true
	},
	{
		id: 'OPTUNA_TPE',
		name: 'Optuna: Tree-structured Parzen Estimator (single-objective)',
		link: 'https://optuna.readthedocs.io/en/stable/reference/samplers/generated/optuna.samplers.TPESampler.html',
		extra: ' Bayesian optimization via Optuna\'s TPE sampler. Use --optuna_sampler/--optuna_pruner to steer.',
		hide_in_custom_generation_strategy: true
	},
	{
		id: 'OPTUNA_CMAES',
		name: 'Optuna: CMA-ES (single-objective)',
		link: 'https://optuna.readthedocs.io/en/stable/reference/samplers/generated/optuna.samplers.CmaEsSampler.html',
		extra: ' Covariance Matrix Adaptation Evolution Strategy via Optuna.',
		hide_in_custom_generation_strategy: true
	},
	{
		id: 'OPTUNA_GP',
		name: 'Optuna: Gaussian Process (single-objective, experimental)',
		link: 'https://optuna.readthedocs.io/en/stable/reference/samplers/generated/optuna.samplers.GPSampler.html',
		italic: true,
		hide_in_custom_generation_strategy: true
	},
	{
		id: 'OPTUNA_RANDOM',
		name: 'Optuna: Random search',
		link: 'https://optuna.readthedocs.io/en/stable/reference/samplers/generated/optuna.samplers.RandomSampler.html',
		hide_in_custom_generation_strategy: true
	},
	{
		id: 'OPTUNA_GRID',
		name: 'Optuna: Grid search',
		link: 'https://optuna.readthedocs.io/en/stable/reference/samplers/generated/optuna.samplers.GridSampler.html',
		hide_in_custom_generation_strategy: true
	},
	{
		id: 'OPTUNA_QMC',
		name: 'Optuna: Quasi-Monte Carlo (experimental)',
		link: 'https://optuna.readthedocs.io/en/stable/reference/samplers/generated/optuna.samplers.QMCSampler.html',
		italic: true,
		hide_in_custom_generation_strategy: true
	},
	{
		id: 'OPTUNA_BruteForce',
		name: 'Optuna: Brute-force search (experimental)',
		link: 'https://optuna.readthedocs.io/en/stable/reference/samplers/generated/optuna.samplers.BruteForceSampler.html',
		italic: true,
		hide_in_custom_generation_strategy: true
	},
	{
		id: 'OPTUNA_NSGAII',
		name: 'Optuna: NSGA-II (multi-objective)',
		link: 'https://optuna.readthedocs.io/en/stable/reference/samplers/generated/optuna.samplers.NSGAIISampler.html',
		hide_in_custom_generation_strategy: true
	},
	{
		id: 'OPTUNA_NSGAIII',
		name: 'Optuna: NSGA-III (multi-objective, many objectives)',
		link: 'https://optuna.readthedocs.io/en/stable/reference/samplers/generated/optuna.samplers.NSGAIIISampler.html',
		hide_in_custom_generation_strategy: true
	},
	{
		id: 'OPTUNA_MOTPE',
		name: 'Optuna: Multi-Objective TPE',
		link: 'https://optuna.readthedocs.io/en/stable/reference/samplers/generated/optuna.samplers.MOTPESampler.html',
		hide_in_custom_generation_strategy: true
	}
];

var valid_models_with_descriptions = Object.fromEntries(
	model_data.map(model => [
		model.id, 
		model.link ? `<a target="_blank" href="${model.link}">${model.italic ? '<i>' + model.name + '</i>' : model.name}</a>${model.extra || ''}` : model.name + (model.extra || '')
	])
);

valid_models_with_descriptions["AUTO"] = "Measure the completed trials, group the problem by practical properties, and choose the next algorithm for each batch with a written reason. Starts with a fixed SOBOL phase and stores decisions and metrics in the run folder, so they are included in the share. Developer runs with an explicit defaults file also write them next to that file.";

var model_list_html = `<ul class="make_markable"><li><strong>AUTO</strong>: ${valid_models_with_descriptions["AUTO"]}</li>${model_data.map(model => `
	<li><strong>${model.id}</strong>: ${valid_models_with_descriptions[model.id]}</li>
`).join('')}</ul>`;

var model_list_html_custom_generation_strategy = `<ul class="make_markable">${model_data.map(model => Object.keys(model).includes("hide_in_custom_generation_strategy") ? "" : `
	<li><strong>${model.id}</strong>: ${valid_models_with_descriptions[model.id]}</li>
`).join('')}</ul>`;

var valid_models = ["AUTO"].concat(model_data.map(model => model.id));

var valid_models_generation_strategy = model_data
    .filter(model => !model.hide_in_custom_generation_strategy)
    .map(model => model.id);

var ao_selection = (auto_optimizer_defaults && auto_optimizer_defaults.selection) || {};
var ao_thresholds = (auto_optimizer_defaults && auto_optimizer_defaults.thresholds) || {};

var regex_path = "^(/([a-zA-Z0-9_-]+/?)*)?$";

var tableData = [
	{
		label: "Partition",
		id: "partition",
		type: "select",
		value: "",
		options: [],
		required: true,
		help: "The Partition your job will run on. This choice may restrict the amount of workers, GPUs, maximum time limits and a few more options."
	},
	{
		label: "Experiment name",
		id: "experiment_name",
		type: "text",
		value: "",
		placeholder: "Name of your experiment (only letters, numbers, and underscores)",
		required: true,
		regex: "^[a-zA-Z0-9_]+$",
		help: "Name of your experiment. Will be used, for example, for the folder name where its results will be saved.",
		regex_does_not_match_text: "The experiment name must consist of alphanumeric characters and underscores only."
	},
	{
		label: "Reservation",
		id: "reservation",
		type: "text",
		value: "",
		placeholder: "Name of your reservation (optional)",
		required: false,
		help: "If you have a reservation, use it here. It makes jobs start faster, but is not technically necessary.",
		regex: "^[a-zA-Z0-9_]*$",
		regex_does_not_match_text: "The reservation name must consist of alphanumeric characters and underscores only."
	},
	{
		label: "Account",
		id: "account",
		type: "text",
		value: "",
		placeholder: "Account the job should run on",
		help: "Depending on which groups you are on, this determines to which account group on the Slurm-system that job should be linked. If left empty, it will solely be determined by your login account.",
		regex: "^[a-zA-Z0-9_]*$",
		regex_does_not_match_text: "The account name must consist of alphanumeric characters and underscores only."
	},
	{
		label: "Memory (in GB)",
		id: "mem_gb",
		type: "number",
		value: 10,
		placeholder: "Memory in GB per worker",
		min: 1,
		max: 1000
	},
	{
		label: "Timeout for the main program",
		id: "time",
		type: "number",
		value: 60,
		placeholder: "Timeout for the whole program",
		min: 1,
		help: "This is the maximum amount of time that your main job will run, spawn jobs and collect results."
	},
	{
		label: "Timeout for a single worker",
		id: "worker_timeout",
		type: "number",
		value: 60,
		placeholder: "Timeout for a single worker",
		min: 1,
		help: "This is the maximum amount of time a single worker may run."
	},
	{
		label: "Maximal number of evaluations",
		id: "max_eval",
		type: "number",
		value: 500,
		placeholder: "Maximum number of evaluations",
		min: 1,
		max: 100000000,
		help: "This number determines how many successful workers in total are needed to end the job properly."
	},
	{
		label: "Max. number of Workers",
		id: "num_parallel_jobs",
		type: "number",
		value: 20,
		placeholder: "Maximum number of workers",
		min: 1,
		max: 100000000,
		help: "The number maximum of workers that can run in parallel. While running, the number may be below this some times."
	},
	{
		label: "GPUs per Worker",
		id: "gpus",
		type: "number",
		value: 0,
		placeholder: "Number of GPUs per worker",
		min: 0,
		max: 10,
		help: "How many GPUs each worker should have."
	},
	{
		label: "Number of random steps",
		id: "num_random_steps",
		type: "number",
		value: 20,
		placeholder: "Number of random steps",
		min: 1,
		help: "At the beginning, some random jobs are started. By default, it is 20. This is needed to 'calibrate' the surrogate model."
	},
	{
		label: "Follow",
		id: "follow",
		type: "checkbox",
		value: 1,
		help: "tail -f the .out-file automatically, so you can see the output as soon as it appears. This does not change the results of OmniOpt2, but only the user-experience. This way, you see results as soon as they are available without needing to manually look for the outfile. Due to it using tail -f internally, you can simply CTRL-c out of it without cancelling the job.",
		info: `With <i>Follow</i>, the job's .out file will automatically be <code style="white-space: pre" class="highlight_me dark_code_bg invert_in_dark_mode">tail -f</code>'d on Slurm-systems. Having this set or not does not change the output of your calculations.`
	},
	{
		label: "Live-Share",
		id: "live_share",
		type: "checkbox",
		value: 0,
		help: "Automatically uploads the results to our servers for 30 days, so you can trace the output live in the browser, without needing SSH.",
		info: "By using this, you agree to have your username published online."
	},
	{
		label: "Send anonymized usage statistics?",
		id: "send_anonymized_usage_stats",
		type: "checkbox",
		value: 1,
		help: "This contains the time the job was started and ended, it's exit code, and runtime-uuid to count the number of unique runs and a 'user-id', which is a hashed output of the aes256 encrypted username/groups combination and some other values, but cannot be traced back to any specific user."
	},
	{
		label: "Constraints",
		id: "constraints",
		type: "text",
		value: "",
		placeholder: "Constraints like 'a + b >= 10', separated by Semicolon (;)",
		info: "Use linear constraints in the form of <code>a*x + b*y - cz <= d</code>, where <code>a</code>, <code>b</code>, <code>c</code>, and <code>d</code> are float constants, and <code>x</code>, <code>y</code>, <code>z</code> are parameter names.There should be no space in each term around the operator <code></code> while there should be a single space around each operator <code>+</code>, <code>-</code>, <code><=</code>, and <code>>=</code>.",
		help: "The constraints allow you to limit values of the hyperparameter space that are allowed. For example, you can set that the sum of all or some parameters must be below a certain number. This may be useful for simulations, or complex functions that have certain limitations depending on the hyperparameters."
	},
	{
		label: "Result-Names",
		id: "result_names",
		type: "text",
		value: "RESULT=min",
		placeholder: "Name of the value that should be searched for, like 'result'",
		required: true,
		regex: /^(((([a-zA-Z][a-zA-Z0-9_]*)(=(min|max)(\s\s*|$))?)(\s|$)?)+)$/,
		help: "A space-separated list of strings to search for in the STDOUT of your program like, for example, the loss. Default is RESULT=min.",
		info: "This is used for the regex to search through the <tt>STDOUT</tt> of your program to find result-values. You can define multiple result values like this: <code class='highlight_me dark_code_bg invert_in_dark_mode'>result1 result2 result3</code>. Can also be defined with min and max: <code class='highlight_me dark_code_bg invert_in_dark_mode'>LOSS=min PERFORMANCE=max ...</code>. Default, if min or max is not specified, is minimizing. Adding values here is the same as doing Multi-Objective-Optimization.",
		regex_does_not_match_text: "The value must consist of one or more alphanumeric identifiers separated by spaces. Each identifier can optionally have an assignment, which can either be '=min' or '=max', which is optional though. Default is min. The assignment must end with a space or the end of the string. Each identifier must start with a letter and can contain letters, numbers, or underscores."

	},
	{
		label: "Run program",
		id: "run_program",
		type: "textarea",
		value: "",
		placeholder: "Your program with parameters",
		required: false,
		info: "Use Variable names like this: <br><code style=\"white-space: pre\" class=\"highlight_me dark_code_bg invert_in_dark_mode\">bash /absolute/path/to/run.sh --lr=%(lr) --epochs=%(epochs)</code>. See <a target=\"_blank\" href=\"tutorials.php?tutorial=run_sh\">this tutorial</a> to learn about the <code>run.sh</code>-file.",
		help: "This is the program that will be optimized. Use placeholder names for places where your hyperparameters should be, like '%(epochs)'. The Run program and Formula tabs are mutually exclusive — exactly one of the two must be filled.",
		append_html:
			"<div id='run_program_tabbar' style='margin-top: 8px; padding-top: 8px; border-top: 1px dashed #ccc; display: flex; gap: 8px; align-items: center;'>" +
			"<button type='button' id='rp_tab_run' class='formula_tab rp_tab rp_tab_active'>Run program</button>" +
			"<button type='button' id='rp_tab_formula' class='formula_tab rp_tab'>Formula</button>" +
			"</div>" +
			"<div style='margin-top: 6px; font-size: 0.85em; color: #555;'>The <i>Run program</i> tab optimizes a script; the <i>Formula</i> tab describes the objective as a math formula (LaTeX or infix).</div>" +
			"<div id='formula_card' style='display: none; margin-top: 10px;'></div>"
	},
	{
		label: "Modules",
		id: "modules",
		type: "textarea",
		value: "",
		placeholder: "ml release/24.10 GCCcore/13.3.0 Python/3.12.3",
		required: false,
		info: "Optional Lmod modules that are loaded before every evaluation. TU Dresden examples: <code style=\"white-space: pre\" class=\"highlight_me dark_code_bg invert_in_dark_mode\">release/24.10 GCCcore/13.3.0 Python/3.12.3</code>, <code style=\"white-space: pre\" class=\"highlight_me dark_code_bg invert_in_dark_mode\">module load release/24.10 GCCcore/13.3.0 Python/3.12.3</code> or <code style=\"white-space: pre\" class=\"highlight_me dark_code_bg invert_in_dark_mode\">ml release/24.10 GCCcore/13.3.0 Python/3.12.3</code> — all three load the same modules. Use <code>module spider &lt;name&gt;</code> or <code>module avail</code> to find available modules. See the <a target=\"_blank\" href=\"https://compendium.hpc.tu-dresden.de/software/modules/\">TU Dresden HPC Environment Modules documentation</a>. Multiple lines are allowed.",
		help: "Loads these Lmod modules in each worker before the virtualenv and your run program start. This replaces a run.sh that only does 'module load ...; python3 ...'. On systems without Lmod (for example a local workstation), the setting is ignored."
	},
	{
		label: "Virtualenv",
		id: "venv",
		type: "text",
		value: "",
		placeholder: "/absolute/path/to/venv",
		required: false,
		info: "Path to a Python virtualenv (the directory containing <code>bin/activate</code>) or directly to its <code>activate</code> script. It is sourced <b>inside each evaluation</b>, after loading the modules and before your run program starts.",
		help: "Loads this virtualenv in each worker independently. The order is: modules → virtualenv → run program. The main OmniOpt2 process is not affected."
	}
];

var hiddenTableData = [
	{
		label: "Run a program once",
		id: "run_program_once",
		type: "textarea",
		value: "",
		placeholder: "The program you want to run to, e.g. download stuff or install stuff once, before the main script starts",
		required: false,
		info: "Use Variable names like this: <br><code style=\"white-space: pre\" class=\"highlight_me dark_code_bg invert_in_dark_mode\">bash /absolute/path/to/run.sh --lr=%(lr) --epochs=%(epochs)</code>. See <a target=\"_blank\" href=\"tutorials.php?tutorial=run_program_once\">this tutorial</a> to learn about the <code>install.sh</code>-file",
		help: "This program will be run exactly once before you run your main program and can run installation stuff for your program, preparing environments, downloading data and so on"
	},

	{
		label: "CPUs per Task",
		id: "cpus_per_task",
		type: "number",
		value: 1,
		placeholder: "CPUs per Task",
		min: 1,
		max: 10,
		help: "How many CPUs should be assigned to each task (for workers)"
	},
	{
		label: "Number of nodes",
		id: "nodes_per_job",
		type: "number",
		value: 1,
		placeholder: "tasks",
		min: 1,
		help: "How many nodes (for each worker)"
	},
	{
		label: "Seed",
		id: "seed",
		type: "number",
		value: "",
		placeholder: "Seed for reproducibility",
		info: "When set, this will make OmniOpt2 runs reproducible, given your program also acts deterministically. If on Sbatch-Systems, you need to have <code style='white-space: pre' class='highlight_me dark_code_bg invert_in_dark_mode'>--generate_all_jobs_at_once</code> enabled, otherwise, runs will not be deterministic!",
		required: false
	},
	{
		label: "Dryrun?",
		id: "dryrun",
		type: "checkbox",
		value: 0,
		help: "Run a dryrun job to determine possible issues quickly. See <a href='tutorials?tutorial=dryrun'>the dryrun tutorial page</a> for more info."
	},
	{
		label: "Debug",
		id: "debug",
		type: "checkbox",
		value: 0,
		help: "This enables more output to be shown. Useful for debugging. Does not change the outcome of your optimization."
	},
	{
		label: "Revert to random",
		id: "revert_to_random_when_seemingly_exhausted",
		type: "checkbox",
		value: 1,
		help: "Reverts to random model if the systematic model cannot generate new points."
	},
	{
		label: "Grid search?",
		id: "gridsearch",
		type: "checkbox",
		value: 0,
		info: "Switches range parameters to choice with <tt>max_eval</tt> number of steps. Converted to int when parameter is int. Only use together with the <i>FACTORIAL</i>-model.",
		help: "This internally converts range parameters to choice parameters by laying them out separated by the max eval number through the search space with intervals. Use FACTORIAL model to make it work properly. Still beta, though! (TOOD)"
	},
	{
		label: "Model",
		id: "model",
		type: "select",
		value: "",
		options: valid_models.map(model => ({ text: model, value: model })),
		required: true,
		info: model_list_html,
		help: "The model chosen here tries to make an informed choice (except SOBOL, which means random search) about where to look for new hyperparameters. Different models are useful for different optimization problems. AUTO starts with a fixed SOBOL phase, then measures every batch and explains why it picks the next algorithm."
	},
	{
		label: "External program for EXTERNAL_GENERATOR",
		id: "external_generator",
		type: "text",
		value: "",
		info: "A call to a program to calculate hyperparameters. <a href='tutorials?tutorial=external_generator' target='_blank'>See this tutorial on how to use external generators</a>. For this option to take effect, the '--model' must be set to 'EXTERNAL_GENERATOR'.",
		required: false
	},
	{
		label: "Number of estimators for RANDOMFOREST",
		id: "n_estimators_randomforest",
		type: "number",
		value: 100,
		info: "The number of trees in the forest for RANDOMFOREST (default: 100). This is ignored when you don't have the --model set to RANDOMFOREST",
		min: 1
	},
	{
		label: "Optuna sampler (overrides the default for OPTUNA_*)",
		id: "optuna_sampler",
		type: "text",
		value: "",
		info: "Overrides the default sampler for OPTUNA_* models. Valid values: tpe, cmaes, gp, random, grid, nsgaii, nsgaiii, motpe, brute_force, qmc. See <a href='https://optuna.readthedocs.io/en/stable/reference/samplers.html' target='_blank'>Optuna's sampler list</a>.",
		required: false
	},
	{
		label: "Optuna pruner",
		id: "optuna_pruner",
		type: "select",
		value: "none",
		options: [
			{ text: "none (NopPruner)", value: "none" },
			{ text: "median (MedianPruner)", value: "median" },
			{ text: "hyperband (HyperbandPruner)", value: "hyperband" },
			{ text: "threshold (ThresholdPruner)", value: "threshold" },
			{ text: "successive_halving (SuccessiveHalvingPruner)", value: "successive_halving" }
		],
		info: "Optuna pruner used for single-objective OPTUNA_* runs. Ignored for multi-objective models."
	},
	{
		label: "Optuna n-startup-trials",
		id: "optuna_n_startup_trials",
		type: "number",
		value: 10,
		info: "How many random trials Optuna runs before its model kicks in (default: 10).",
		min: 0
	},
	{
		label: "Optuna multivariate TPE",
		id: "optuna_multivariate",
		type: "checkbox",
		value: 0,
		info: "Pass --multivariate to Optuna's TPE sampler (default: false)."
	},
	{
		label: "Optuna group TPE",
		id: "optuna_group",
		type: "checkbox",
		value: 0,
		info: "Pass --group to Optuna's TPE sampler (default: false)."
	},
	{
		label: "Optuna constraints support",
		id: "optuna_constraints",
		type: "checkbox",
		value: 0,
		info: "Pass an empty constraints function to Optuna's samplers (default: false)."
	},
	{
		label: "Optuna n-ei-candidates",
		id: "optuna_n_ei_candidates",
		type: "number",
		value: 0,
		info: "n_ei_candidates for Optuna's TPE sampler (default: 0 -> Optuna's own default).",
		min: 0
	},
	{
		label: "Optuna storage URL",
		id: "optuna_storage",
		type: "text",
		value: "",
		info: "Optuna storage URL. If empty, a sqlite file in the run folder is used (default).",
		required: false
	},
	{
		label: "Optuna study name",
		id: "optuna_study_name",
		type: "text",
		value: "omniopt_study",
		info: "Optuna study name (default: omniopt_study)."
	},
	{
		label: "Optuna do not load existing study",
		id: "optuna_no_load_if_exists",
		type: "checkbox",
		value: 0,
		info: "Do NOT load an existing Optuna study - always start fresh."
	},
	{
		label: "Optuna extra iters per suggest call",
		id: "optuna_extra_iters",
		type: "number",
		value: 1,
		info: "How many extra trials Optuna's model runs per OmniOpt suggest call (default: 1).",
		min: 1
	},
	{
		label: "Installation-Method",
		id: "installation_method",
		type: "select",
		value: "",
		options: [
			{
				text: "Use git clone to clone OmniOpt2",
				value: "clone"
			},
			{
				text: "Use pip and install OmniOpt2 from pypi (may not be the latest version)",
				value: "pip"
			}
		],
		required: true,
		info: "Changes the way OmniOpt2 is installed.",
		help: "Pip has the latest fully tested version, while Github may be more cutting edge, but may has avoidable bugs",
		use_in_curl_bash: true
	},
	{
		label: "Run-Mode",
		id: "run_mode",
		type: "select",
		value: "",
		options: [
			{
				text: "Locally or on a HPC system",
				value: "local"
			},
			{
				text: "Docker",
				value: "docker"
			}
		],
		required: true,
		info: "Changes the curl-command and how omniopt is installed and executed.",
		help: "If set to docker, it will run in a local docker container."
	},
	{
		label: "Disable TQDM",
		id: "disable_tqdm",
		type: "checkbox",
		value: 0,
		info: "Disable TQDM."
	},
	{
		label: "Verbose TQDM?",
		id: "verbose_tqdm",
		type: "checkbox",
		value: 0,
		info: "Show more verbose TQDM output."
	},
	{
		label: "Force local execution?",
		id: "force_local_execution",
		type: "checkbox",
		value: 0,
		info: "Forces local execution, even when SLURM is installed."
	},
	{
		label: "Auto exclude defective hosts?",
		id: "auto_exclude_defective_hosts",
		type: "checkbox",
		value: 0,
		info: "If set, before each evaluation there is a tiny test run on the GPU (if available) to test if the GPU is working properly. If not, the host chosen will be added to the excluded hosts list automatically."
	},
	{
		label: "Show SIXEL general?",
		id: "show_sixel_general",
		type: "checkbox",
		value: 0,
		info: "Show sixel general."
	},
	{
		label: "Show SIXEL trial-index-to-result?",
		id: "show_sixel_trial_index_result",
		type: "checkbox",
		value: 0,
		info: "Show sixel trial-index-to-result."
	},
	{
		label: "Show SIXEL scatter?",
		id: "show_sixel_scatter",
		type: "checkbox",
		value: 0,
		info: "Show sixel scatter graphic."
	},
	{
		label: "Show worker percentage table?",
		id: "show_worker_percentage_table_at_end",
		type: "checkbox",
		value: 0,
		info: "Shows a table of the workers percentage at the end."
	},
	{
		label: "Optimization with combined criteria?",
		id: "occ",
		type: "checkbox",
		value: 0,
		info: "Use optimization with combined criteria (OCC)."
	},
	{
		label: "Optimization with combined criteria type",
		id: "occ_type",
		type: "select",
		value: "euclid",
		options: [
			{
				text: "Calculate the euclidean distance to the origo of the search space",
				value: "euclid"
			},
			{
				text: "Calculate the geometric distance to the origo of the search space",
				value: "geometric"
			},
			{
				text: "Calculate the signed harmonic distance to the origo of the search space",
				value: "signed_harmonic"
			},
		],
		required: true,
		info: "How to merge multiple results into one. Doesn't affect single result jobs or jobs with specified multiple result names.",
		help: "How to merge multiple results into one."
	},
	{
		label: "No sleep?",
		id: "no_sleep",
		type: "checkbox",
		value: 0,
		info: "Disables sleeping in certain parts of the code."
	},
	{
		label: "Use srun instead of sbatch?",
		id: "slurm_use_srun",
		type: "checkbox",
		value: 0,
		info: "Use srun instead of sbatch for starting slurm jobs"
	},
	{
		label: "Verbose break run search table?",
		id: "verbose_break_run_search_table",
		type: "checkbox",
		value: 0,
		info: "Show a verbose table when the break_run_search is run."
	},
	{
		label: "Abbreviate job names?",
		id: "abbreviate_job_names",
		type: "checkbox",
		value: 0,
		info: "Abbreviate job names (Running -> R, Pending -> P and so on)."
	},
	{
		label: "Main process GB",
		id: "main_process_gb",
		type: "number",
		value: 8,
		info: "How much RAM the main process should have. Default is 8GB.",
		min: 1
	},
	{
		label: "Nr. of Evals per Arm",
		id: "nr_evals_per_arm",
		type: "number",
		value: 1,
		info: "Number of evaluations per arm (hyperparameter combination) to check deviation from random initialization.",
		min: 1
	},
	{
		label: "Max nr. of zero results",
		id: "max_nr_of_zero_results",
		type: "number",
		value: 50,
		info: "Max nr. of jobs where the fetch_next_trial is empty to be considered as search space exhausted",
		min: 1
	},
	{
		label: "Slurm-Signal-Delay",
		id: "slurm_signal_delay_s",
		type: "number",
		value: 0,
		info: "When the workers end, they get a signal so your program can react to it. Default is 0, but set it to any number of seconds you wish your program to be able to react to USR1.",
		min: 0
	},

	{
		label: "Max nr. failed jobs",
		id: "max_failed_jobs",
		type: "number",
		value: 0,
		info: "How many failed jobs should suffice to cancel the whole job. If set to 0 or not at all, it will be --max_eval.",
		min: 0
	},
	{
		label: "Exclude",
		id: "exclude",
		type: "text",
		value: "",
		placeholder: "A comma separated list of values of excluded nodes (taurusi8009,taurusi8010)",
		required: false,
		regex: "^([a-zA-Z0-9_]+,?)*([a-zA-Z0-9_]+)*$",
		info: "A comma separated list of values of excluded nodes (taurusi8009,taurusi8010)",
		regex_does_not_match_text: "The value must consist of one or more alphanumeric identifiers (letters, numbers, or underscores), separated by commas. No leading or trailing commas are allowed."
	},

	{
		label: "Username",
		id: "username",
		type: "text",
		value: "",
		placeholder: "The username that will be used for OmniOpt2 share, if used at all",
		required: false,
		regex: "^([a-zA-Z0-9_]+,?)*([a-zA-Z0-9_]+)*$",
		regex_does_not_match_text: "The value must consist of one or more alphanumeric identifiers (letters, numbers, or underscores), separated by commas. No leading or trailing commas are allowed."
	},
	{
		label: "Generation strategy",
		id: "generation_strategy",
		onblur: function() { 
			toggle_model_warning_for_custom_generation_strategy();
		},
		onfocus: function() { 
			toggle_model_warning_for_custom_generation_strategy();
		},
		onkeypress: function() { 
			toggle_model_warning_for_custom_generation_strategy();
		},
		onchange: function() { 
			toggle_model_warning_for_custom_generation_strategy();
		},
		type: "text",
		value: "",
		info: `A comma-separated list of strings of the form 'MODELNAME=count', for example, <code style="white-space: pre" class="highlight_me dark_code_bg invert_in_dark_mode">SOBOL=10,BOTORCH_MODULAR=20,SOBOL=10</code>. This will override the number of random steps and the --model option. Valid models are: ${model_list_html_custom_generation_strategy}`,
		required: false,
		regex: `^((?:${valid_models_generation_strategy.join("|")})+=\\d+,?)*$`,
		help: "Specify a custom generation strategy",
		regex_does_not_match_text: `The value must consist of one or more strategies from the list: ${valid_models_generation_strategy.join(", ")}. Each strategy must be followed by '=<number>' and can be separated by commas. No trailing commas are allowed.`
	},
	{
		label: "Root venv dir",
		id: "root_venv_dir",
		type: "text",
		value: "",
		info: "An absolute path where the virtual env should be installed to",
		required: false,
		regex: regex_path,
		regex_does_not_match_text: "The value must be a valid directory path, which can include alphanumeric characters, underscores, hyphens, and forward slashes. Each segment of the path must start and end with a valid character, and no trailing slashes are allowed at the end.",
		help: "Path where the virtual env should be installed to",
	},
	{
		label: "Slurm-Dependencies",
		id: "dependency",
		type: "text",
		value: "",
		info: "A string like afterok:<job_id>, afternotok:<job_id>, after:<job_id>, afterany:<job_id>, singleton or omniopt_singleton, while singleton allows only one slurm job of that job to be running and omniopt_singleton uses all existing OmniOpt2 jobs as a list that needs to be finished before this job starts. Multiple dependencies can be separated by commas.",
		required: false,
		regex: "^((afterok:[0-9]+|afternotok:[0-9]+|after:[0-9]+|afterany:[0-9]+|omniopt_singleton|singleton)(,(afterok:[0-9]+|afternotok:[0-9]+|after:[0-9]+|afterany:[0-9]+|omniopt_singleton|singleton))*)*$",
		regex_does_not_match_text: "The value must be a valid Slurm dependency string, e.g., afterok:12345, afterany:67890, or singleton. Multiple dependencies must be separated by commas without spaces.",
	},
	{
		label: "Workdir",
		id: "workdir",
		type: "text",
		value: "",
		info: "An absolute path what the working directory of jobs should be",
		required: false,
		regex: regex_path,
		regex_does_not_match_text: "The value must be a valid directory path, which can include alphanumeric characters, underscores, hyphens, and forward slashes. Each segment of the path must start and end with a valid character, and no trailing slashes are allowed at the end.",
	},
	{
		label: "Do not JIT-Compile",
		id: "dont_jit_compile",
		type: "checkbox",
		value: 0,
		info: "JIT-Compiling makes the model fitting faster by Just-in-Time-Compiling the Python-Code creating new models"
	},
	{
		label: "Fit out of design",
		id: "fit_out_of_design",
		type: "checkbox",
		value: 0,
		info: "Ignore data points outside of the design to improve generation-of-points-speed"
	},
	{
		label: "Refit on Cross-Validation",
		id: "refit_on_cv",
		type: "checkbox",
		value: 0,
		info: "Enable warm-fitting for Cross-validation on model-fitting (may lead to better results, but is slower)"
	},
	{
		label: "Show a table at the end showing how much time was spent at the different iterations of the model to create new points",
		id: "show_generate_time_table",
		type: "checkbox",
		value: 0
	},
	{
		label: "Don't warm-start-refitting",
		id: "dont_warm_start_refitting",
		type: "checkbox",
		value: 0,
		info: "Disable warm-fitting for model-fitting"
	},
	{
		label: "Max. attempts for generating new points",
		id: "max_attempts_for_generation",
		type: "number",
		value: 20,
		placeholder: "Number of attempts for generating the sets of new hyperparameters",
		min: 1,
	},
	{
		label: "num_restarts Option for optimizer_options",
		id: "num_restarts",
		type: "number",
		value: 20,
		placeholder: "Number of restarts for the Optimizer",
		min: 1,
	},
	{
		label: "raw_samples Option for the optimizer_options",
		id: "raw_samples",
		type: "number",
		value: 1024,
		placeholder: "Number of raw samples for the Optimizer",
		min: 1,
	},
	{
		label: "Maximal number of retrials after jobs have been abandoned",
		id: "max_abandoned_retrial",
		type: "number",
		value: 16,
		placeholder: "Maximum number of retrials to get when a job is abandoned post-generation",
		min: 20,
	},
	{
		label: "Maximal number of parallel sruns when stating jobs",
		id: "max_num_of_parallel_sruns",
		type: "number",
		value: 16,
		placeholder: "Max number of parallel sruns to be started. More = faster job startup time but also more load on Slurm controller",
		min: 1,
	},
	{
		label: "Number of parallel worker generators",
		id: "number_of_generators",
		type: "number",
		value: 1,
		placeholder: "Number of automatic worker generators",
		min: 1
	},
	{
		label: "Force float ranges to be converted to choice",
		id: "force_choice_for_ranges",
		type: "checkbox",
		value: 0,
		info: "Force float ranges to be converted to choice; makes searching faster."
	},
	{
		label: "Disable input transformations",
		id: "no_transform_inputs",
		type: "checkbox",
		value: 0,
		info: "Skip transforming input parameters (e.g., scaling, encoding) before training. Speeds up generation but may hurt model quality."
	},
	{
		label: "Also fit jobs that were abandoned",
		id: "fit_abandoned",
		type: "checkbox",
		value: 0,
		info: "Use jobs that were abandoned while fitting a new model."
	},
	{
		label: "Disable target normalization",
		id: "no_normalize_y",
		type: "checkbox",
		value: 0,
		info: "Avoid normalizing the output (objective) values. Faster, but less stable when outputs vary in scale."
	},
	{
		label: "Verbose",
		id: "verbose",
		type: "checkbox",
		value: 0,
		help: "This enables more output to be shown. Useful for debugging. Does not change the outcome of your Optimization."
	},
	{
		label: "Generate all jobs at once",
		id: "generate_all_jobs_at_once",
		type: "checkbox",
		value: 1,
		help: "This generates all hyperparameter sets for the set of workers at once."
	},
	{
		label: "Save sqlite3 database",
		id: "save_to_database",
		type: "checkbox",
		value: 0,
		help: "Saves your data in a SQLite3 database, useful but makes OmniOpt2 slower"
	},
	{
		label: "Flame-Graph",
		id: "flame_graph",
		type: "checkbox",
		value: 0,
		help: "Enable flame-graphing. Makes everything slower, but creates a flame graph"
	},
	{
		label: "CPU Monitor",
		id: "local_cpu_monitor",
		type: "checkbox",
		value: 0,
		help: "Show a live CPU/RAM monitor (via executor_backend.CPUMonitor) while local jobs run. Only active without SLURM and with --num_parallel_jobs > 1; replaces the tqdm bar while active."
	},
	{
		label: "Automatically checkout to latest checked version",
		id: "checkout_to_latest_tested_version",
		type: "checkbox",
		value: 0,
		help: "For every commit, the CI pipeline checks all the tests and if they succeed, create a new version tag. If this is activated, you get the latest version that was tested properly and where all tests succeeded. If disabled, you may get the newest version, but it may have preventable bugs."
	},
	{
		label: "Math formula (LaTeX / infix)",
		id: "formula",
		type: "textarea",
		value: "",
		placeholder: "e.g. f(x, y) = x**2 + 2*x*y + y**2",
		help: "An optional math formula that defines the objective. When set, OmniOpt2 will auto-generate a run-program and derive hyperparameter suggestions. Use LaTeX (\\\\sigma, \\\\sum, \\\\frac) or Python-style infix (sin(x), 2*x + y). Switching to this field hides the run_program textarea; exactly one of the two must be filled."
	},
	{
		label: "Wait until ended",
		id: "wait_until_ended",
		type: "checkbox",
		value: 0,
		help: "Wait until the SLURM job has ended and then print its full log. While waiting, a transient spinner shows the job's estimated start time when available.",
		info: `With <i>Wait until ended</i>, OmniOpt2 stays on the login node until the submitted SLURM job finishes, then dumps the job's log and exits.`
	},
	{
		label: "Formula mode",
		id: "formula_mode",
		type: "select",
		options: [
			{value: "auto", text: "Auto-detect (recommended)"},
			{value: "latex", text: "LaTeX (\\\\sigma, \\\\sum, \\\\frac)"},
			{value: "infix", text: "Infix (Python-style: 2*x + sin(y))"}
		],
		value: "auto",
		help: "How to interpret --formula: 'auto' (default), 'latex' or 'infix'."
	},
	{
		label: "AUTO defaults file",
		id: "auto_optimizer_defaults_file",
		type: "text",
		value: "",
		info: "Optional path to a different AUTO defaults JSON. Leave empty to use .tools/auto_optimizer_defaults.json, which is also the file the GUI reads.",
		help: "Use this to run a meta-optimization that tunes the AUTO settings on another defaults file."
	},
	{
		label: "AUTO minimum observations",
		id: "auto_optimizer_min_observations",
		type: "number",
		value: ao_selection.min_observations_for_dynamic !== undefined ? ao_selection.min_observations_for_dynamic : 4,
		min: 1,
		info: "AUTO will not switch algorithms until this many completed trials are available.",
		help: "Higher values are safer but slower to react. Lower values react earlier but can be noisy."
	},
	{
		label: "AUTO performance bonus",
		id: "auto_optimizer_performance_bonus",
		type: "number",
		value: ao_selection.performance_bonus !== undefined ? ao_selection.performance_bonus : 0.25,
		min: 0,
		info: "How strongly models that already worked well in this run are preferred.",
		help: "Set to 0 to ignore measured model history; raise it to exploit the best model faster."
	},
	{
		label: "AUTO exploration jitter",
		id: "auto_optimizer_exploration_jitter",
		type: "number",
		value: ao_selection.exploration_jitter !== undefined ? ao_selection.exploration_jitter : 0.03,
		min: 0,
		info: "Tiny deterministic score noise that breaks ties without making results random.",
		help: "Use 0 for fully deterministic ties, or a small value to avoid always picking the same near-tied model."
	},
	{
		label: "AUTO hysteresis margin",
		id: "auto_optimizer_hysteresis_margin",
		type: "number",
		value: ao_selection.hysteresis_margin !== undefined ? ao_selection.hysteresis_margin : 0.03,
		min: 0,
		info: "Keep the current model when it is within this score margin of the best model.",
		help: "Prevents unnecessary switching between almost equally good algorithms."
	},
	{
		label: "AUTO fallback model",
		id: "auto_optimizer_fallback_model",
		type: "select",
		value: ao_selection.fallback_model || "BOTORCH_MODULAR",
		options: valid_models.filter(model => model !== "AUTO").map(model => ({text: model, value: model})),
		info: "Model used when AUTO has no usable recommendation or not enough data.",
		help: "BOTORCH_MODULAR is a robust general fallback."
	},
	{
		label: "AUTO default group score",
		id: "auto_optimizer_default_group_score",
		type: "number",
		value: (auto_optimizer_defaults && auto_optimizer_defaults.default_group_score !== undefined) ? auto_optimizer_defaults.default_group_score : 0.3,
		min: 0,
		info: "Score used for a model in a problem group that has no explicit mapping.",
		help: "Raise it if unknown models should get more chances."
	},
	{
		label: "AUTO high dimension parameters",
		id: "auto_optimizer_high_dimension_parameters",
		type: "number",
		value: ao_thresholds.high_dimension_parameters !== undefined ? ao_thresholds.high_dimension_parameters : 20,
		min: 1,
		info: "Parameter count where a problem starts to count as high dimensional.",
		help: "Used by the grouping step before any model is chosen."
	},
	{
		label: "AUTO low dimension parameters",
		id: "auto_optimizer_low_dimension_parameters",
		type: "number",
		value: ao_thresholds.low_dimension_parameters !== undefined ? ao_thresholds.low_dimension_parameters : 12,
		min: 1,
		info: "Parameter count below which a problem counts as low dimensional.",
		help: "Used together with roughness and spatial autocorrelation."
	},
	{
		label: "AUTO expensive runtime seconds",
		id: "auto_optimizer_expensive_runtime_seconds",
		type: "number",
		value: ao_thresholds.expensive_runtime_seconds !== undefined ? ao_thresholds.expensive_runtime_seconds : 120,
		min: 1,
		info: "Median runtime in seconds that marks a problem as expensive.",
		help: "Expensive problems favor sample efficient models."
	},
	{
		label: "AUTO very expensive runtime seconds",
		id: "auto_optimizer_very_expensive_runtime_seconds",
		type: "number",
		value: ao_thresholds.very_expensive_runtime_seconds !== undefined ? ao_thresholds.very_expensive_runtime_seconds : 600,
		min: 1,
		info: "Median runtime in seconds that marks a problem as very expensive HPC work.",
		help: "Use this to distinguish GPU or HPC jobs from merely slow local jobs."
	},
	{
		label: "AUTO moderate runtime seconds",
		id: "auto_optimizer_moderate_runtime_seconds",
		type: "number",
		value: ao_thresholds.moderate_runtime_seconds !== undefined ? ao_thresholds.moderate_runtime_seconds : 30,
		min: 1,
		info: "Median runtime in seconds that marks a problem as moderate cost.",
		help: "Between cheap and expensive."
	},
	{
		label: "AUTO near zero fraction",
		id: "auto_optimizer_near_zero_fraction",
		type: "number",
		value: ao_thresholds.near_zero_fraction !== undefined ? ao_thresholds.near_zero_fraction : 0.25,
		min: 0,
		info: "Fraction of near-zero values that marks near-zero-heavy data.",
		help: "The log shows the measured near-zero share for every batch."
	},
	{
		label: "AUTO discrete unique ratio",
		id: "auto_optimizer_discrete_unique_ratio",
		type: "number",
		value: ao_thresholds.discrete_unique_ratio !== undefined ? ao_thresholds.discrete_unique_ratio : 0.35,
		min: 0,
		info: "Unique-value ratio below which a parameter counts as discrete.",
		help: "Discrete problems favor TPE, BO_MIXED, grid or factorial search."
	},
	{
		label: "AUTO multiple basin holes",
		id: "auto_optimizer_multimodal_holes",
		type: "number",
		value: ao_thresholds.multimodal_holes !== undefined ? ao_thresholds.multimodal_holes : 3,
		min: 0,
		info: "Hole count in the loss surface that marks a problem with multiple basins.",
		help: "Measured with the lightweight component and hole analysis."
	},
	{
		label: "AUTO roughness threshold",
		id: "auto_optimizer_roughness_threshold",
		type: "number",
		value: ao_thresholds.roughness_threshold !== undefined ? ao_thresholds.roughness_threshold : 0.5,
		min: 0,
		info: "Normalized roughness that marks a surface as rugged.",
		help: "Rugged or noisy surfaces favor TPE, random forest or random search."
	},
	{
		label: "AUTO noise threshold",
		id: "auto_optimizer_noise_threshold",
		type: "number",
		value: ao_thresholds.noise_threshold !== undefined ? ao_thresholds.noise_threshold : 0.4,
		min: 0,
		info: "Noise ratio that marks a problem as noisy.",
		help: "Computed from nearby points with similar parameters."
	},
	{
		label: "AUTO plateau length",
		id: "auto_optimizer_plateau_length",
		type: "number",
		value: ao_thresholds.plateau_length !== undefined ? ao_thresholds.plateau_length : 5,
		min: 1,
		info: "Trials without improvement that mark a plateau.",
		help: "Plateaus can trigger a more exploratory model."
	},
	{
		label: "AUTO topology resolution",
		id: "auto_optimizer_topology_resolution",
		type: "number",
		value: ao_thresholds.topology_resolution !== undefined ? ao_thresholds.topology_resolution : 22,
		min: 8,
		info: "Grid resolution for the lightweight component and hole analysis.",
		help: "Higher values see finer structures but cost more time."
	},
	{
		label: "AUTO nearest neighbors",
		id: "auto_optimizer_knn_neighbors",
		type: "number",
		value: ao_thresholds.knn_neighbors !== undefined ? ao_thresholds.knn_neighbors : 6,
		min: 2,
		info: "Neighbor count for smoothness, noise and spatial autocorrelation.",
		help: "Small values see local structure; larger values smooth noise."
	},
	{
		label: "AUTO maximum analysis rows",
		id: "auto_optimizer_max_analysis_rows",
		type: "number",
		value: ao_thresholds.max_analysis_rows !== undefined ? ao_thresholds.max_analysis_rows : 400,
		min: 20,
		info: "Maximum rows used for the quadratic analysis of very large runs.",
		help: "Caps runtime on huge HPC result sets while keeping a representative sample."
	}
];
