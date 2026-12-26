uint i=thread_position_in_grid.x;float v=data[i];
out0[i]=params[2]==0?0.0f:(v<params[0]?0.0f:(v>params[1]?1.0f:(v-params[0])*params[2]));
