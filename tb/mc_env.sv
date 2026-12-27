// -----------------------------------------------------------------------
// mc_env.sv - agent + scoreboard + coverage
// -----------------------------------------------------------------------
class mc_env extends uvm_env;
    `uvm_component_utils(mc_env)

    mc_agent      agt;
    mc_scoreboard sb;
    mc_coverage   cov;

    function new(string name, uvm_component parent);
        super.new(name, parent);
    endfunction

    function void build_phase(uvm_phase phase);
        super.build_phase(phase);
        agt = mc_agent     ::type_id::create("agt", this);
        sb  = mc_scoreboard::type_id::create("sb",  this);
        cov = mc_coverage  ::type_id::create("cov", this);
    endfunction

    function void connect_phase(uvm_phase phase);
        agt.mon.in_ap .connect(sb.img_imp);
        agt.mon.out_ap.connect(sb.res_imp);
        sb.check_ap   .connect(cov.analysis_export);
    endfunction

endclass
