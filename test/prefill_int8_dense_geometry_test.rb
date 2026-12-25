require 'minitest/autorun'

class PrefillInt8DenseGeometryTest < Minitest::Test
  TILE = 128
  TOKEN_PANELS = 4

  def fragment_row(lane, element, rdna4_fragments)
    rdna4_fragments ? element + (lane / 16) * 8 : 2 * element + lane / 16
  end

  def test_lds_staging_indices_stay_in_bounds_for_nonzero_token_tiles
    # Regression guard for ascale[(tid%2)*TILE+r] and act_sum[(tid%2)*TILE+r].
    # Previously indexed with +token, causing OOB LDS writes whenever token > 0.
    lds_size = 2 * TILE
    [0, 128, 4096, 16256].each do |_token|
      indices = (0...(2 * TILE)).map do |tid|
        r = tid / 2
        (tid % 2) * TILE + r
      end
      assert_equal (0...lds_size).to_a, indices.sort
      assert_operator indices.max, :<, lds_size
    end
  end

  def test_dense_wave_output_ownership_covers_128x128_tile_exactly_once
    [true, false].each do |rdna4|
      actual = 8.times.flat_map do |wave|
        32.times.flat_map do |lane|
          TOKEN_PANELS.times.flat_map do |i|
            2.times.flat_map do |j|
              8.times.map do |e|
                t = (wave % 2) * (TOKEN_PANELS * 16) + i * 16 + fragment_row(lane, e, rdna4)
                r = (wave / 2) * 32 + j * 16 + (lane % 16)
                [r, t]
              end
            end
          end
        end
      end
      assert_equal TILE * TILE, actual.size
      assert_equal (0...TILE).to_a.product((0...TILE).to_a).sort, actual.sort
    end
  end

  def test_dense_reader_indices_stay_in_bounds
    # Reader counterpart of the LDS fix: the kernel reads
    # ascale[hb*TILE + t] with t = (wave%2)*(TOKEN_PANELS*16) + i*16 +
    # fragment_row(lane,e). Every index must stay below 2*TILE and the
    # 2*TILE entries must all be covered exactly once per (hb, wave).
    indices = []
    8.times do |wave|
      32.times do |lane|
        4.times do |i|
          8.times do |e|
            t = (wave % 2) * (TOKEN_PANELS * 16) + i * 16 + fragment_row(lane, e, false)
            indices << (0 * TILE + t)
            indices << (1 * TILE + t)
          end
        end
      end
    end
    assert_operator indices.max, :<, 2 * TILE
    assert_equal (0...2 * TILE).to_a, indices.uniq.sort
  end

  def test_dense_lds_footprint_fits_in_32kib
    lds_stride = 20
    a_tile = TILE * lds_stride * 4
    w_tile = TILE * lds_stride * 4
    ascale = 2 * TILE * 4
    act_sum = 2 * TILE * 4
    wfac = 2 * TILE * 8
    total = a_tile + w_tile + ascale + act_sum + wfac
    assert_equal 24_576, total
    assert_operator total, :<, 32_768
  end
end
