"""Bound long serial reductions without changing their floating-point order.

Each slice carries the exact FP32 Kahan/extremum state to the next dispatch.
Explicit completion bounds individual command-buffer duration. No volume is
downloaded, and no CPU arithmetic substitutes for a device reduction.
"""

from fast_ants._kernels import load_kernel
from fast_ants.backends.metal.runtime import mx

SLICE=262144


def zero(ctx,n):
    return ctx.call('serial_state_zero',load_kernel(__package__,'serial_state_zero.metal'),{},[(n,)],n)


def complete(ctx,*state):
    ctx.finish(*state);ctx.control_guards['serial_watchdog_slices']+=1


def range32(ctx,data):
    state=ctx.call('range_serial_init',load_kernel(__package__,'range_serial_init.metal'),{'data':data},[(2,)],1)
    for start in range(1,data.size,SLICE):
        state=ctx.call('range_serial_slice',load_kernel(__package__,'range_serial_slice.metal'),
          {'data':data,'state':state,'meta':ctx.meta(start,min(start+SLICE,data.size))},[(2,)],1)
        complete(ctx,state)
    return state


def maximum_vector(ctx,field,spacing):
    n=field.size//3;maximum=zero(ctx,1);selected=ctx.meta(0);gspacing=ctx.upload(spacing)
    for start in range(0,n,SLICE):
        maximum,selected=ctx.call('maximum_vector_serial_slice',load_kernel(__package__,'maximum_vector_serial_slice.metal'),
          {'field':field,'spacing':gspacing,'scores':maximum,'indices':selected,'meta':ctx.meta(n,start,min(start+SLICE,n))},
          [(1,),(1,)],1,[mx.float32,mx.uint32])
        complete(ctx,maximum,selected)
    return ctx.call('maximum_vector_serial_finish',load_kernel(__package__,'maximum_vector_serial_finish.metal'),
                    {'field':field,'selected':selected,'meta':ctx.meta(n)},[(3,)],1)


def norms(ctx,values):
    state=zero(ctx,3)
    for start in range(0,values.size,SLICE):
        state=ctx.call('norm_reduce_serial_slice',load_kernel(__package__,'norm_reduce_serial_slice.metal'),
          {'data':values,'state':state,'meta':ctx.meta(start,min(start+SLICE,values.size))},[(3,)],1)
        complete(ctx,state)
    return ctx.call('norm_reduce_serial_finish',load_kernel(__package__,'norm_reduce_serial_finish.metal'),
                    {'state':state,'meta':ctx.meta(values.size)},[(2,)],1)


def cc_score(ctx,score,valid):
    state=zero(ctx,2);count=ctx.meta(0)
    for start in range(0,score.size,SLICE):
        state,count=ctx.call('cc_reduce_serial_slice',load_kernel(__package__,'cc_reduce_serial_slice.metal'),
          {'score':score,'valid':valid,'state':state,'counts':count,'meta':ctx.meta(start,min(start+SLICE,score.size))},
          [(2,),(1,)],1,[mx.float32,mx.uint32])
        complete(ctx,state,count)
    return ctx.call('cc_reduce_serial_finish',load_kernel(__package__,'cc_reduce_serial_finish.metal'),
                    {'state':state,'counts':count},[(1,),(1,)],1,[mx.float32,mx.uint32])


def moments(ctx,data):
    nz,ny,nx=data.shape;total=zero(ctx,4);correction=zero(ctx,4)
    for start in range(0,data.size,SLICE):
        total,correction=ctx.call('moments_serial_slice',load_kernel(__package__,'moments_serial_slice.metal'),
          {'data':data,'totals':total,'corrections':correction,'meta':ctx.meta(nx,ny,nz,start,min(start+SLICE,data.size))},[(4,),(4,)],1)
        complete(ctx,total,correction)
    return total
