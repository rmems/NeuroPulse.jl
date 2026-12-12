# SPDX-License-Identifier: MIT OR Apache-2.0
# Consumer contract examples; no telemetry, external packages, or hardware.
# Standalone: julia --project=. test/spikenaut_interop.jl

using NeuroPulse
using Test

@testset "Spikenaut interop examples" begin
    @testset "Neuron-major image and NeuroPulse readout boundary" begin
        # Each group of three Q8.8 words belongs to one neuron; the first
        # and last neurons fire. One-hot checks below pin their row identity.
        words = zeros(Int16, 48)
        words[1:3] .= (256, -128, 64)
        words[46:48] .= (-64, 512, 32)
        weights = permutedims(reshape(Float64.(words) ./ 256, 3, 16))
        mask = falses(16)
        mask[1] = mask[16] = true
        scores = transpose(weights) * Float64.(mask)
        @test size(weights) == (16, 3)
        # Small multiples of 1/256 sum exactly in Float64 here.
        @test scores == [0.75, 1.5, 0.375] # comfort, temp, power

        # Separate one-hot masks catch a swap that the combined score misses.
        for (neuron, expected) in ((1, [1.0, -0.5, 0.25]), (16, [-0.25, 2.0, 0.125]))
            one_hot = falses(16)
            one_hot[neuron] = true
            @test transpose(weights) * Float64.(one_hot) == expected
        end

        # Generic K×N exports group all 16 neurons for each output channel.
        channel_major = zeros(Int16, 48)
        channel_major[[1, 16, 17, 32, 33, 48]] .= (256, -64, -128, 512, 64, 32)
        neuron_major =
            [channel_major[channel*16+neuron+1] for neuron = 0:15 for channel = 0:2]
        @test neuron_major == words
        @test channel_major != words

        for readout in (Float32.(mask), Float32.(scores))
            # Isolate density scoring so the expected update is unambiguous.
            router = RegionRouter(
                n_regions = 2,
                n_out = length(readout),
                config = RoutingConfig(1.0f0, 0.0f0, 0.0f0, 0.1f0, 0.0f0, 1.0f-8),
                inhibition_matrix = zeros(Float32, 2, 2),
            )
            regions = [ActivityRegion(0.0f0, readout), ActivityRegion(1.0f0, readout)]
            @test update_routing!(router, regions) === nothing
            @test sum(router.routing_weights) ≈ 1.0f0
            @test router.routing_weights ≈ Float32[1/(1+exp(1)), exp(1)/(1+exp(1))]
            @test router.tick_count == 1

            wrong_width = [ActivityRegion(0.0f0, readout[1:(end-1)]), regions[2]]
            @test_throws ArgumentError update_routing!(router, wrong_width)
            for bad_rate in (-0.01f0, 1.01f0, Float32(NaN), Float32(Inf))
                bad = [ActivityRegion(bad_rate, readout), regions[2]]
                @test_throws ArgumentError update_routing!(router, bad)
            end
        end
    end

    @testset "Host tick and signed Q8.8 reference examples" begin
        # Reference arithmetic, not an event ingestion API or a UART test.
        elapsed_ms = [0, 499, 500, 999, 1000]
        @test fld.(elapsed_ms, 500) == [0, 0, 1, 1, 2]

        # Parameter endpoints, sub-step truncation, and the UART clamp.
        grid_values = [-128.0, -1/256, -1/512, 0.0, 1/512, 1/256, 127.99609375]
        @test trunc.(Int, 256 .* grid_values) == [-32768, -1, 0, 0, 0, 1, 32767]
        uart_words = trunc.(Int, 256 .* clamp.([-128.0f0, 128.0f0], -127.99f0, 127.99f0))
        @test uart_words == [-32765, 32765]
        # Presence must survive encoding; a merely nonzero sub-step does not.
        event_markers = [0.0f0, 0.001f0, 1.0f0 / 256]
        @test trunc.(Int, 256 .* event_markers) == [0, 0, 1]
    end

    @test read(joinpath(@__DIR__, "..", "docs", "interop.md")) ==
          read(joinpath(@__DIR__, "..", "docs", "src", "interop.md"))
end
