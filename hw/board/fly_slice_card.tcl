# Execute Phase 2 Avalon-MM verification vectors on the Stratix V card via System Console.
# Usage:
#   system-console -cli -disable_readline --script=fly_slice_card.tcl CMDFILE </dev/null
# Supports the exact same W / POLL / E / P command format as hw/sim/tb_fly_slice.sv,
# coalescing consecutive W and E lines into burst master_write_32 / master_read_32 calls
# for fast JTAG throughput (~100 KB/s over FT232H).
if {[info commands exit] eq ""} {
    proc exit {{code 0}} { puts "exit status $code"; flush stdout; error "exit $code" }
}
lassign $argv CMD

set m ""
foreach p [get_service_paths master] {
    if {[catch {set c [claim_service master $p flyslice]}]} continue
    if {![catch {set v [master_read_32 $c 0 1]}] && [expr {$v}] == 0xFB020001} {
        set m $c
        break
    }
    close_service master $c
}
if {$m eq ""} {
    puts "ERROR: no JTAG master reaching fly_slice_host (SYSID 0xFB020001); is the .sof loaded?"
    exit 1
}

proc rd32 {addr} {
    global m
    return [expr {[master_read_32 $m $addr 1]}]
}

# Flush coalesced contiguous writes
set wr_base -1
set wr_buf {}
proc flush_wr {} {
    global m wr_base wr_buf
    if {[llength $wr_buf] == 0} return
    master_write_32 $m $wr_base $wr_buf
    set wr_base -1
    set wr_buf {}
}

# Flush coalesced contiguous expect reads
set rd_base -1
set rd_exp {}
set checks 0
set fails 0
proc flush_rd {} {
    global m rd_base rd_exp checks fails
    set n [llength $rd_exp]
    if {$n == 0} return
    set got_list [master_read_32 $m $rd_base $n]
    for {set i 0} {$i < $n} {incr i} {
        set got [expr {[lindex $got_list $i]}]
        set exp [expr {[lindex $rd_exp $i]}]
        incr checks
        if {$got != $exp} {
            set a [expr {$rd_base + 4 * $i}]
            puts [format "FAIL: addr 0x%05x got 0x%08x expected 0x%08x" $a $got $exp]
            incr fails
            if {$fails >= 20} {
                puts "FAIL: aborting after 20 mismatches"
                exit 2
            }
        }
    }
    set rd_base -1
    set rd_exp {}
}

puts [format "fly_slice_host: SYSID=0x%08x STATUS=0x%08x" [rd32 0x0] [rd32 0x4]]
set fi [open $CMD r]
set t0 [clock milliseconds]
set nw 0

while {[gets $fi line] >= 0} {
    set line [string trim $line]
    if {$line eq ""} continue
    set tok [split $line]
    set op [lindex $tok 0]
    if {$op eq "W"} {
        flush_rd
        set a [expr "0x[lindex $tok 1]"]
        set v [expr "0x[lindex $tok 2]"]
        if {$wr_base >= 0 && $a == ($wr_base + 4 * [llength $wr_buf]) && [llength $wr_buf] < 256} {
            lappend wr_buf $v
        } else {
            flush_wr
            set wr_base $a
            set wr_buf [list $v]
        }
        incr nw
    } elseif {$op eq "E"} {
        flush_wr
        set a [expr "0x[lindex $tok 1]"]
        set v [expr "0x[lindex $tok 2]"]
        if {$rd_base >= 0 && $a == ($rd_base + 4 * [llength $rd_exp]) && [llength $rd_exp] < 256} {
            lappend rd_exp $v
        } else {
            flush_rd
            set rd_base $a
            set rd_exp [list $v]
        }
    } elseif {$op eq "POLL"} {
        flush_wr
        flush_rd
        set tw [clock milliseconds]
        while {[rd32 0x4] & 1} {
            after 20
            if {[clock milliseconds] - $tw > 120000} {
                puts [format "FAIL: POLL timeout (step_done=%d)" [rd32 0x50]]
                exit 3
            }
        }
    } elseif {$op eq "P"} {
        flush_wr
        flush_rd
        set lbl [lindex $tok 1]
        set a [expr "0x[lindex $tok 2]"]
        set v [rd32 $a]
        puts [format "READ %s = 0x%08x (%u)" $lbl $v $v]
        flush stdout
    }
}
flush_wr
flush_rd
close $fi
close_service master $m
set dt [expr {([clock milliseconds] - $t0) / 1000.0}]
if {$fails == 0} {
    puts [format "PASS: %d checks, 0 mismatches (%d writes, %.2f s)" $checks $nw $dt]
    return
} else {
    puts [format "FAIL: %d/%d mismatches" $fails $checks]
    error [format "FAIL: %d/%d mismatches" $fails $checks]
}
